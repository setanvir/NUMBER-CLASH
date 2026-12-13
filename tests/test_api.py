from fastapi.testclient import TestClient

from api.index import REGRESSION_NAMES, CLASSIFICATION_NAMES, app, normalize_database_url


client = TestClient(app)


def test_health_and_models():
    health = client.get("/api/health")
    assert health.status_code == 200
    hdata = health.json()
    assert hdata["status"] in ("ok", "degraded")
    assert hdata["models_trained"] is True
    assert "database" in hdata

    models_resp = client.get("/api/models")
    assert models_resp.status_code == 200
    data = models_resp.json()
    assert len(data["regression"]) == 5
    assert len(data["classification"]) == 3
    assert "feature_importance" in data
    assert "dataset_info" in data
    assert "benchmark" in data
    assert "Binary Search" in data["benchmark"]["average_attempts"]


def test_all_regression_algorithms_complete_game():
    for algo in REGRESSION_NAMES:
        secret = 63
        start = client.post(
            "/api/game/start",
            json={"mode": "machine_guesses", "algorithm": algo, "minimum": 1, "maximum": 100, "player_name": "Tester"},
        )
        assert start.status_code == 200, f"Failed start for {algo}: {start.text}"
        data = start.json()
        gid = data["game_id"]
        low, high = 1, 100
        used = []
        for _ in range(100):
            guess = data["guess"]
            assert low <= guess <= high
            assert guess not in used
            used.append(guess)
            if guess == secret:
                fin = client.post("/api/game/feedback", json={"game_id": gid, "feedback": "CORRECT"})
                assert fin.status_code == 200
                assert fin.json()["status"] == "finished"
                break
            fb = "LOW" if guess < secret else "HIGH"
            if fb == "LOW":
                low = max(low, guess + 1)
            else:
                high = min(high, guess - 1)
            step = client.post("/api/game/feedback", json={"game_id": gid, "feedback": fb})
            assert step.status_code == 200
            data = step.json()
        else:
            raise AssertionError(f"{algo} did not finish within 100 attempts")


def test_custom_range_machine_guesses():
    start = client.post(
        "/api/game/start",
        json={"mode": "machine_guesses", "algorithm": "Random Forest", "minimum": 500, "maximum": 600, "player_name": "RangeUser"},
    )
    assert start.status_code == 200
    data = start.json()
    assert 500 <= data["guess"] <= 600


def test_contradiction_and_finished_game_guards():
    start = client.post(
        "/api/game/start",
        json={"mode": "machine_guesses", "algorithm": "KNN", "minimum": 1, "maximum": 2},
    )
    assert start.status_code == 200
    gid = start.json()["game_id"]
    first = start.json()["guess"]
    # Force impossible interval if first==1 and HIGH, or first==2 and LOW
    bad_fb = "HIGH" if first == 1 else "LOW"
    resp = client.post("/api/game/feedback", json={"game_id": gid, "feedback": bad_fb})
    assert resp.status_code == 422

    fin = client.post("/api/game/feedback", json={"game_id": gid, "feedback": "CORRECT"})
    assert fin.status_code == 200
    after = client.post("/api/game/feedback", json={"game_id": gid, "feedback": "LOW"})
    assert after.status_code == 409


def test_all_classification_algorithms_and_validation():
    for algo in CLASSIFICATION_NAMES:
        start = client.post(
            "/api/game/start",
            json={"mode": "human_guesses", "algorithm": algo, "minimum": 1, "maximum": 100, "player_name": f"Cls_{algo}"},
        )
        assert start.status_code == 200
        gid = start.json()["game_id"]
        resp = client.post("/api/game/guess", json={"game_id": gid, "guess": 50})
        assert resp.status_code == 200
        body = resp.json()
        assert body["feedback"] in ("TOO LOW", "TOO HIGH", "CORRECT")
        assert body["prediction_available"] is False
        assert body["fallback_reason"]
        if body["status"] == "active":
            dup = client.post("/api/game/guess", json={"game_id": gid, "guess": 50})
            assert dup.status_code == 422
            oor = client.post("/api/game/guess", json={"game_id": gid, "guess": 999})
            assert oor.status_code == 422


def test_personalized_classifier_trains_after_threshold():
    player = "PersonalizedTester"
    # Generate 10 distinct sessions with >= 50 total decisions covering both halves
    for session_idx in range(10):
        start = client.post(
            "/api/game/start",
            json={"mode": "human_guesses", "algorithm": "Logistic Regression", "minimum": 1, "maximum": 1000, "player_name": player},
        )
        assert start.status_code == 200
        gid = start.json()["game_id"]
        for _step in range(6):
            state = client.get(f"/api/game/{gid}").json()
            if state["status"] == "finished":
                break
            low, high = state["low"], state["high"]
            mid = (low + high) // 2
            # Alternate choosing lower half and upper half so both classes exist
            candidate = low if (session_idx % 2 == 0) else high
            if candidate in state["guesses"]:
                candidate = mid
            res = client.post("/api/game/guess", json={"game_id": gid, "guess": candidate})
            assert res.status_code == 200
            if res.json()["status"] == "finished":
                break

    # Next session should now have >= 50 decisions across >= 10 sessions and produce a genuine prediction
    final_start = client.post(
        "/api/game/start",
        json={"mode": "human_guesses", "algorithm": "SVM", "minimum": 1, "maximum": 1000, "player_name": player},
    )
    assert final_start.status_code == 200
    final_guess = client.post("/api/game/guess", json={"game_id": final_start.json()["game_id"], "guess": 500})
    assert final_guess.status_code == 200
    data = final_guess.json()
    assert data["prediction_available"] is True
    assert data["ai_prediction"] in ("LOWER_HALF", "UPPER_HALF")
    assert data["ai_confidence"] is not None


def test_invalid_inputs_and_history_dashboard_retrain():
    assert client.post("/api/game/start", json={"mode": "machine_guesses", "algorithm": "SVM", "minimum": 1, "maximum": 100}).status_code == 400
    assert client.post("/api/game/start", json={"mode": "machine_guesses", "algorithm": "KNN", "minimum": 50, "maximum": 50}).status_code == 400
    assert client.post("/api/game/start", json={"mode": "machine_guesses", "algorithm": "KNN", "minimum": 1, "maximum": 100, "player_name": "   "}).status_code == 422
    assert client.get("/api/game/nonexistent-id").status_code == 404

    dash = client.get("/api/dashboard")
    assert dash.status_code == 200
    djson = dash.json()
    assert "prediction_stats" in djson
    assert "live_training_data" in djson

    hist = client.get("/api/history")
    assert hist.status_code == 200
    assert isinstance(hist.json(), list)

    retrain = client.post("/api/models/retrain", json={"seed": 42, "games": 400})
    assert retrain.status_code == 200
    assert retrain.json()["status"] == "success"


def test_database_url_normalization():
    url1, backend1, persistent1 = normalize_database_url("postgres://user:pass@host/db?sslmode=require")
    assert url1 == "postgresql+psycopg://user:pass@host/db?sslmode=require"
    assert backend1 == "postgresql"
    assert persistent1 is True

    url2, backend2, _ = normalize_database_url("postgresql://user:pass@host/db")
    assert url2 == "postgresql+psycopg://user:pass@host/db"
    assert backend2 == "postgresql"
