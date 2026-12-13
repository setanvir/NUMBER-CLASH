from api.index import (
    CLS_FEATURES,
    REG_FEATURES,
    compute_feature_importance,
    generate_training_data,
    make_cls_models,
    make_reg_models,
)


def test_dataset_shapes_and_targets():
    Xr, yr, gr, Xc, yc, gc = generate_training_data(seed=7, games=300)
    assert Xr.shape[1] == 8 and Xc.shape[1] == 8
    assert len(Xr) == len(yr) == len(gr)
    assert len(Xc) == len(yc) == len(gc)
    assert set(yc).issubset({"LOWER_HALF", "UPPER_HALF"})


def test_all_estimators_fit_and_predict_and_feature_importance():
    Xr, yr, _gr, Xc, yc, _gc = generate_training_data(seed=8, games=300)
    for name, model in make_reg_models().items():
        model.fit(Xr, yr)
        assert len(model.predict(Xr[:2])) == 2
        fi = compute_feature_importance(model, REG_FEATURES)
        if name in ("Decision Tree", "Random Forest", "Linear Regression", "Ridge"):
            assert fi["supported"] is True
            assert len(fi["features"]) == len(REG_FEATURES)
        else:
            assert fi["supported"] is False

    for name, model in make_cls_models().items():
        model.fit(Xc, yc)
        assert len(model.predict(Xc[:2])) == 2
        assert model.predict_proba(Xc[:2]).shape == (2, 2)
        fi = compute_feature_importance(model, CLS_FEATURES)
        if name == "Logistic Regression":
            assert fi["supported"] is True
            assert len(fi["features"]) == len(CLS_FEATURES)
        else:
            assert fi["supported"] is False
