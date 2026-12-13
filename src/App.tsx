import { useCallback, useEffect, useState } from 'react'
import {
  Activity,
  ArrowDown,
  ArrowRight,
  BrainCircuit,
  ChartNoAxesCombined,
  Check,
  CircleHelp,
  Cpu,
  Gamepad2,
  History,
  Home,
  Layers3,
  Lightbulb,
  LoaderCircle,
  Menu,
  Play,
  RotateCcw,
  ShieldCheck,
  Sparkles,
  Target,
  Trophy,
  User,
  X,
  Zap,
} from 'lucide-react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'

const API = import.meta.env.VITE_API_URL || ''
const ACTIVE_GAME_KEY = 'number_clash_active_game'

type Metrics = { reg: Record<string, any>; cls: Record<string, any> }
type FeatureImportanceInfo = {
  supported: boolean
  method: string
  features: { feature: string; importance: number }[]
}
type ModelResponse = {
  regression: string[]
  classification: string[]
  metrics: Metrics
  feature_importance?: {
    reg: Record<string, FeatureImportanceInfo>
    cls: Record<string, FeatureImportanceInfo>
  }
  dataset_info?: {
    reg_features: string[]
    cls_features: string[]
    reg_rows: number
    cls_rows: number
    reg_train_rows: number
    reg_test_rows: number
    cls_train_rows: number
    cls_test_rows: number
    split_strategy: string
    simulated_games: number
    seed: number
  }
  training: any
  benchmark?: { sample_count: number; average_attempts: Record<string, number>; seed: number }
  notes: string
}
type Game = {
  game_id: string
  mode: string
  algorithm: string
  player_name?: string
  minimum: number
  maximum: number
  low?: number
  high?: number
  attempts?: number
  guess?: number
  guesses?: number[]
  feedbacks?: string[]
  raw_prediction?: number
  fallback_used?: boolean
  prediction_source?: string
  personal_events_count?: number
  personal_sessions_count?: number
  required_events?: number
  required_sessions?: number
}
type Screen = 'home' | 'modes' | 'machine' | 'human' | 'dashboard' | 'history' | 'algorithms' | 'learn'
type SystemStatus = 'checking' | 'online' | 'offline'

const ROUTE_TO_SCREEN: Record<string, Screen> = {
  '/': 'home',
  '/play': 'modes',
  '/game/machine': 'machine',
  '/game/human': 'human',
  '/dashboard': 'dashboard',
  '/history': 'history',
  '/algorithms': 'algorithms',
  '/learn': 'learn',
}

const SCREEN_TO_ROUTE: Record<Screen, string> = {
  home: '/',
  modes: '/play',
  machine: '/game/machine',
  human: '/game/human',
  dashboard: '/dashboard',
  history: '/history',
  algorithms: '/algorithms',
  learn: '/learn',
}

function getScreenFromPath(pathname: string): Screen {
  const clean = pathname.replace(/\/+$/, '') || '/'
  return ROUTE_TO_SCREEN[clean] || 'home'
}

const regDescriptions: Record<string, string> = {
  KNN: 'Finds similar historical game states and averages the outcomes of their nearest neighbors.',
  'Decision Tree': 'Learns a sequence of decision rules from past game states.',
  'Random Forest': 'Combines many decision trees to produce an averaged prediction.',
  'Linear Regression': 'Fits a linear relationship between game-state features and the secret number.',
  Ridge: 'Uses regularized linear regression to reduce coefficient sensitivity.',
}

const clsDescriptions: Record<string, string> = {
  'Logistic Regression': 'Estimates the probability of a lower-half or upper-half next guess.',
  SVM: 'Finds a decision boundary between historical lower-half and upper-half choices.',
  'Gaussian Naive Bayes': 'Uses feature likelihoods and Bayes’ rule to predict the next direction.',
}

async function api<T = any>(path: string, options?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(`${API}${path}`, {
      ...options,
      headers: { 'Content-Type': 'application/json', ...(options?.headers || {}) },
    })
  } catch {
    throw new Error('Cannot reach the Number Clash API server. Ensure the Python backend is running.')
  }

  const rawText = await response.text()
  let data: any = null
  if (rawText) {
    try {
      data = JSON.parse(rawText)
    } catch {
      throw new Error(
        `Server returned non-JSON response (HTTP ${response.status}). Check that the backend API is running.`
      )
    }
  }

  if (!response.ok) {
    throw new Error(data?.detail || `Request failed (HTTP ${response.status})`)
  }
  if (data === null) {
    throw new Error(`Empty response received from server (HTTP ${response.status}).`)
  }
  return data as T
}

function App() {
  const [screen, setScreen] = useState<Screen>(() => getScreenFromPath(window.location.pathname))
  const [systemStatus, setSystemStatus] = useState<SystemStatus>('checking')
  const [healthInfo, setHealthInfo] = useState<any>(null)
  const [models, setModels] = useState<ModelResponse | null>(null)
  const [dashboard, setDashboard] = useState<any>(null)
  const [history, setHistory] = useState<any[]>([])
  const [busy, setBusy] = useState(false)
  const [notice, setNotice] = useState('')
  const [game, setGame] = useState<Game | null>(null)
  const [machineGuess, setMachineGuess] = useState<any>(null)
  const [feedbackBusy, setFeedbackBusy] = useState(false)
  const [humanGuess, setHumanGuess] = useState('')
  const [humanResult, setHumanResult] = useState<any>(null)
  const [regAlgorithm, setRegAlgorithm] = useState('KNN')
  const [clsAlgorithm, setClsAlgorithm] = useState('Logistic Regression')
  const [minInput, setMinInput] = useState('1')
  const [maxInput, setMaxInput] = useState('100')
  const [playerName, setPlayerName] = useState('Player')
  const [mobileMenu, setMobileMenu] = useState(false)
  const [retrainMessage, setRetrainMessage] = useState('')
  const [retrainBusy, setRetrainBusy] = useState(false)

  const navigate = useCallback((nextScreen: Screen, replace = false) => {
    setScreen(nextScreen)
    setMobileMenu(false)
    const targetPath = SCREEN_TO_ROUTE[nextScreen]
    if (window.location.pathname !== targetPath) {
      if (replace) {
        window.history.replaceState({ screen: nextScreen }, '', targetPath)
      } else {
        window.history.pushState({ screen: nextScreen }, '', targetPath)
      }
    }
  }, [])

  const refresh = useCallback(async () => {
    try {
      const [hl, m, d, h] = await Promise.all([
        api('/api/health'),
        api<ModelResponse>('/api/models'),
        api('/api/dashboard'),
        api<any[]>('/api/history'),
      ])
      setHealthInfo(hl)
      setModels(m)
      setDashboard(d)
      setHistory(h)
      setSystemStatus(hl?.status === 'ok' ? 'online' : 'offline')
    } catch (e: any) {
      setSystemStatus('offline')
      setNotice(`Backend unavailable: ${e.message}`)
    }
  }, [])

  useEffect(() => {
    refresh()
  }, [refresh])

  // Restore active game across browser page refresh on /game/machine or /game/human
  useEffect(() => {
    const onPopState = () => {
      const s = getScreenFromPath(window.location.pathname)
      setScreen(s)
      setMobileMenu(false)
    }
    window.addEventListener('popstate', onPopState)
    return () => window.removeEventListener('popstate', onPopState)
  }, [])

  useEffect(() => {
    if ((screen === 'machine' || screen === 'human') && !game) {
      const savedId = sessionStorage.getItem(ACTIVE_GAME_KEY)
      if (!savedId) {
        navigate('modes', true)
        return
      }
      api<any>(`/api/game/${savedId}`)
        .then((saved) => {
          const restored: Game = {
            game_id: saved.game_id || saved.id,
            mode: saved.mode,
            algorithm: saved.algorithm,
            player_name: saved.player_name,
            minimum: saved.minimum ?? 1,
            maximum: saved.maximum ?? 100,
            low: saved.low,
            high: saved.high,
            attempts: saved.attempts,
            guesses: saved.guesses || [],
            feedbacks: saved.feedbacks || [],
          }
          setGame(restored)
          if (saved.mode === 'machine_guesses') {
            const guesses = saved.guesses || []
            setMachineGuess({
              ...restored,
              guess: guesses[guesses.length - 1],
              finished: saved.status === 'finished',
              history: guesses,
            })
            if (screen !== 'machine') navigate('machine', true)
          } else {
            const feedbacks = saved.feedbacks || []
            const lastFb = feedbacks[feedbacks.length - 1]
            setHumanResult({
              status: saved.status,
              low: saved.low,
              high: saved.high,
              attempts: saved.attempts,
              secret: saved.secret,
              guesses: saved.guesses || [],
              feedbacks,
              feedback: lastFb === 'LOW' ? 'TOO LOW' : lastFb === 'HIGH' ? 'TOO HIGH' : lastFb,
            })
            if (screen !== 'human') navigate('human', true)
          }
        })
        .catch(() => {
          sessionStorage.removeItem(ACTIVE_GAME_KEY)
          navigate('modes', true)
        })
    }
  }, [screen, game, navigate])

  const go = (s: Screen) => {
    setNotice('')
    navigate(s)
    if (s === 'dashboard' || s === 'history' || s === 'home' || s === 'algorithms') {
      refresh()
    }
  }

  const parsedMin = Number(minInput)
  const parsedMax = Number(maxInput)
  const cleanName = playerName.trim()
  const setupError = !cleanName
    ? 'Please enter a player name.'
    : !Number.isInteger(parsedMin) || !Number.isInteger(parsedMax)
      ? 'Minimum and maximum must be whole integers.'
      : parsedMin < 1 || parsedMax > 100000
        ? 'Range bounds must stay between 1 and 100,000.'
        : parsedMax <= parsedMin
          ? 'Maximum number must be greater than minimum number.'
          : ''

  const startGame = async (mode: 'machine_guesses' | 'human_guesses') => {
    if (busy || setupError) {
      if (setupError) setNotice(setupError)
      return
    }
    setBusy(true)
    setNotice('')
    setMachineGuess(null)
    setHumanResult(null)
    setHumanGuess('')
    try {
      const g = await api<Game>('/api/game/start', {
        method: 'POST',
        body: JSON.stringify({
          mode,
          algorithm: mode === 'machine_guesses' ? regAlgorithm : clsAlgorithm,
          minimum: parsedMin,
          maximum: parsedMax,
          player_name: cleanName,
        }),
      })
      setGame(g)
      sessionStorage.setItem(ACTIVE_GAME_KEY, g.game_id)
      if (mode === 'machine_guesses') {
        setMachineGuess({ ...g, attempts: 1, history: [g.guess] })
      } else {
        setHumanResult({
          status: 'active',
          low: g.minimum,
          high: g.maximum,
          attempts: 0,
          guesses: [],
          personal_events_count: g.personal_events_count ?? 0,
          personal_sessions_count: g.personal_sessions_count ?? 0,
          required_events: g.required_events ?? 50,
          required_sessions: g.required_sessions ?? 10,
        })
      }
      go(mode === 'machine_guesses' ? 'machine' : 'human')
    } catch (e: any) {
      setNotice(e.message)
    } finally {
      setBusy(false)
    }
  }

  const sendFeedback = async (feedback: string) => {
    if (!game || feedbackBusy || machineGuess?.finished) return
    setFeedbackBusy(true)
    setNotice('')
    try {
      const result = await api<any>('/api/game/feedback', {
        method: 'POST',
        body: JSON.stringify({ game_id: game.game_id, feedback }),
      })
      if (result.status === 'finished') {
        setMachineGuess((old: any) => ({
          ...old,
          finished: true,
          attempts: result.attempts,
          history: result.guesses || old?.history || [],
        }))
        setNotice(`Machine found your number in ${result.attempts} attempts.`)
        sessionStorage.removeItem(ACTIVE_GAME_KEY)
        refresh()
      } else {
        setMachineGuess((old: any) => ({
          ...old,
          ...result,
          attempts: result.attempts,
          history: result.guesses || [...(old?.history || []), result.guess],
        }))
      }
    } catch (e: any) {
      setNotice(e.message)
    } finally {
      setFeedbackBusy(false)
    }
  }

  const submitHumanGuess = async () => {
    if (!game || feedbackBusy || !humanGuess || humanResult?.status === 'finished') return
    const num = Number(humanGuess)
    const rangeLow = humanResult?.low ?? game.minimum
    const rangeHigh = humanResult?.high ?? game.maximum
    const priorGuesses: number[] = humanResult?.guesses || []

    if (!Number.isInteger(num)) {
      setNotice('Please enter a valid whole number.')
      return
    }
    if (num < rangeLow || num > rangeHigh) {
      setNotice(`Guess must be between ${rangeLow} and ${rangeHigh}.`)
      return
    }
    if (priorGuesses.includes(num)) {
      setNotice(`You already tried ${num}. Pick a different number.`)
      return
    }

    setFeedbackBusy(true)
    setNotice('')
    try {
      const result = await api<any>('/api/game/guess', {
        method: 'POST',
        body: JSON.stringify({ game_id: game.game_id, guess: num }),
      })
      setHumanResult(result)
      setHumanGuess('')
      if (result.status === 'finished') {
        sessionStorage.removeItem(ACTIVE_GAME_KEY)
        refresh()
      }
    } catch (e: any) {
      setNotice(e.message)
    } finally {
      setFeedbackBusy(false)
    }
  }

  const restart = () => {
    sessionStorage.removeItem(ACTIVE_GAME_KEY)
    setGame(null)
    setMachineGuess(null)
    setHumanResult(null)
    setHumanGuess('')
    go('modes')
  }

  const navItems: [Screen, string, any][] = [
    ['home', 'Home', Home],
    ['modes', 'Play', Gamepad2],
    ['dashboard', 'ML Lab', ChartNoAxesCombined],
    ['history', 'History', History],
    ['algorithms', 'Algorithms', Layers3],
    ['learn', 'How AI Learns', Lightbulb],
  ]

  const regMetrics = Object.entries(models?.metrics?.reg || {}).map(([name, m]: any) => ({
    name,
    MAE: m.mae,
    RMSE: m.rmse,
  }))
  const clsMetrics = Object.entries(models?.metrics?.cls || {}).map(([name, m]: any) => ({
    name,
    Accuracy: m.accuracy,
    F1: Math.round(m.f1 * 100),
  }))

  const activeNavScreen: Screen =
    screen === 'machine' || screen === 'human' ? 'modes' : screen

  return (
    <div className="app-shell">
      <div className="ambient ambient-one" />
      <div className="ambient ambient-two" />
      <header className="topbar">
        <button className="brand" onClick={() => go('home')}>
          <span className="brand-mark">
            <BrainCircuit size={22} />
          </span>
          <span>
            <b>
              NUMBER <span>CLASH</span>
            </b>
            <small>HUMAN VS MACHINE</small>
          </span>
        </button>
        <nav className="desktop-nav" aria-label="Primary navigation">
          {navItems.map(([id, label, Icon]) => (
            <button
              key={id}
              className={activeNavScreen === id ? 'nav-link active' : 'nav-link'}
              onClick={() => go(id)}
            >
              <Icon size={15} />
              {label}
            </button>
          ))}
        </nav>
        <div className="top-actions">
          <span
            className={`live-dot ${
              systemStatus === 'offline' ? 'offline' : systemStatus === 'checking' ? 'checking' : ''
            }`}
          />
          <span className="system-label">
            {systemStatus === 'online'
              ? 'ML SYSTEM ONLINE'
              : systemStatus === 'checking'
                ? 'CHECKING ML API'
                : 'ML SYSTEM OFFLINE'}
          </span>
          <button
            className="icon-button mobile-toggle"
            aria-label="Toggle navigation menu"
            onClick={() => setMobileMenu(!mobileMenu)}
          >
            <Menu size={19} />
          </button>
          <button className="play-small" onClick={() => go('modes')}>
            <Play size={14} fill="currentColor" /> Play now
          </button>
        </div>
        {mobileMenu && (
          <div className="mobile-nav">
            {navItems.map(([id, label, Icon]) => (
              <button key={id} onClick={() => go(id)}>
                <Icon size={16} />
                {label}
              </button>
            ))}
          </div>
        )}
      </header>
      <main className="main-content">
        {notice && (
          <div className="notice" role="alert">
            <CircleHelp size={17} />
            <span>{notice}</span>
            <button aria-label="Dismiss notification" onClick={() => setNotice('')}>
              <X size={15} />
            </button>
          </div>
        )}
        {screen === 'home' && (
          <HomePage
            onPlay={() => go('modes')}
            onDashboard={() => go('dashboard')}
            dashboard={dashboard}
          />
        )}
        {screen === 'modes' && (
          <ModesPage
            onStart={startGame}
            busy={busy}
            reg={regAlgorithm}
            setReg={setRegAlgorithm}
            cls={clsAlgorithm}
            setCls={setClsAlgorithm}
            minInput={minInput}
            setMinInput={setMinInput}
            maxInput={maxInput}
            setMaxInput={setMaxInput}
            playerName={playerName}
            setPlayerName={setPlayerName}
            setupError={setupError}
            models={models}
          />
        )}
        {screen === 'machine' && game && (
          <MachinePage
            game={game}
            state={machineGuess}
            algorithm={game.algorithm || regAlgorithm}
            busy={feedbackBusy}
            onFeedback={sendFeedback}
            onRestart={restart}
          />
        )}
        {screen === 'human' && game && (
          <HumanPage
            game={game}
            result={humanResult}
            value={humanGuess}
            setValue={setHumanGuess}
            busy={feedbackBusy}
            onSubmit={submitHumanGuess}
            onRestart={restart}
          />
        )}
        {screen === 'dashboard' && (
          <DashboardPage
            models={models}
            dashboard={dashboard}
            healthInfo={healthInfo}
            regMetrics={regMetrics}
            clsMetrics={clsMetrics}
            onRefresh={refresh}
            onRetrain={async () => {
              if (retrainBusy) return
              setRetrainBusy(true)
              setRetrainMessage('Training eight estimators on fresh reproducible data…')
              try {
                const r = await api<any>('/api/models/retrain', {
                  method: 'POST',
                  body: JSON.stringify({ seed: 42, games: 1800 }),
                })
                setRetrainMessage(
                  `Retraining complete · ${r.training.reg_rows.toLocaleString()} regression rows · ${r.training.cls_rows.toLocaleString()} classification rows`
                )
                await refresh()
              } catch (e: any) {
                setRetrainMessage(`Retraining failed: ${e.message}`)
              } finally {
                setRetrainBusy(false)
              }
            }}
            retrainBusy={retrainBusy}
            retrainMessage={retrainMessage}
          />
        )}
        {screen === 'history' && <HistoryPage history={history} onRefresh={refresh} />}
        {screen === 'algorithms' && <AlgorithmsPage models={models} />}
        {screen === 'learn' && <LearnPage />}
      </main>
      <footer className="footer">
        <div className="footer-brand">
          <span className="brand-mark small">
            <BrainCircuit size={16} />
          </span>
          <b>NUMBER CLASH</b>
        </div>
        <span>One Mind. One Machine. One Winning Number.</span>
        <span className="footer-right">SUPERVISED ML PROJECT · 2026</span>
      </footer>
    </div>
  )
}

function SectionHeading({
  eyebrow,
  title,
  description,
}: {
  eyebrow: string
  title: string
  description: string
}) {
  return (
    <div className="section-heading">
      <div className="eyebrow">
        <span /> {eyebrow}
      </div>
      <h1>{title}</h1>
      <p>{description}</p>
    </div>
  )
}

function HomePage({ onPlay, onDashboard, dashboard }: any) {
  return (
    <div className="home-page">
      <section className="hero">
        <div className="hero-copy">
          <div className="eyebrow">
            <span /> THE INTELLIGENCE SHOWDOWN
          </div>
          <h1>
            One mind.
            <br />
            <em>One machine.</em>
            <br />
            One winning number.
          </h1>
          <p className="hero-description">
            A battle of intuition and machine learning. Challenge an intelligent opponent powered by
            seven supervised algorithms — and discover who guesses smarter.
          </p>
          <div className="hero-actions">
            <button className="button-primary" onClick={onPlay}>
              <Play size={16} fill="currentColor" /> Enter the arena <ArrowRight size={16} />
            </button>
            <button className="button-secondary" onClick={onDashboard}>
              <Activity size={16} /> Explore ML Lab
            </button>
          </div>
          <div className="hero-proof">
            <div className="avatar-stack">
              <span>H</span>
              <span>
                <Cpu size={15} />
              </span>
            </div>
            <div>
              <b>HUMAN INTELLIGENCE VS AI</b>
              <small>7 algorithm families · 8 estimators · 2 game modes</small>
            </div>
          </div>
        </div>
        <div className="hero-art">
          <div className="orbit orbit-a" />
          <div className="orbit orbit-b" />
          <div className="hero-glow" />
          <div className="number-core">
            <div className="core-top">
              <span className="live-dot" /> AI THINKING
            </div>
            <div className="core-number">?</div>
            <div className="core-caption">THE NUMBER IS OUT THERE</div>
          </div>
          <div className="float-card float-card-left">
            <User size={16} />
            <span>HUMAN</span>
            <b>01</b>
          </div>
          <div className="float-card float-card-right">
            <BrainCircuit size={16} />
            <span>AI MODEL</span>
            <b>07</b>
          </div>
          <div className="floating-chip chip-one">
            KNN <span>ACTIVE</span>
          </div>
          <div className="floating-chip chip-two">
            PREDICT <ArrowRight size={12} />
          </div>
          <div className="hero-grid" />
        </div>
      </section>
      <section className="stats-strip">
        <Stat value={dashboard?.total_games ?? '—'} label="GAMES PLAYED" icon={Gamepad2} />
        <Stat value="07" label="ALGORITHM FAMILIES" icon={Cpu} />
        <Stat value="02" label="GAME MODES" icon={Target} />
        <Stat value="PYTHON" label="ML BACKEND" icon={Zap} />
      </section>
      <section className="home-modes">
        <div className="section-top">
          <div>
            <div className="eyebrow">
              <span /> CHOOSE YOUR CHALLENGE
            </div>
            <h2>Two ways to clash.</h2>
          </div>
          <button className="text-link" onClick={onPlay}>
            Explore game modes <ArrowRight size={15} />
          </button>
        </div>
        <div className="mode-preview-grid">
          <div
            className="mode-preview machine-preview clickable"
            role="button"
            tabIndex={0}
            onClick={onPlay}
            onKeyDown={(e) => e.key === 'Enter' && onPlay()}
          >
            <div className="mode-icon blue">
              <Cpu size={22} />
            </div>
            <div className="mode-tag">MODE 01 · AI CHALLENGE</div>
            <h3>
              Machine guesses
              <br />
              your number.
            </h3>
            <p>
              Think of a secret number. Watch the ML models narrow it down using your feedback.
            </p>
            <div className="mode-preview-bottom">
              <span>REGRESSION MODE</span>
              <ArrowRight size={18} />
            </div>
          </div>
          <div
            className="mode-preview human-preview clickable"
            role="button"
            tabIndex={0}
            onClick={onPlay}
            onKeyDown={(e) => e.key === 'Enter' && onPlay()}
          >
            <div className="mode-icon purple">
              <User size={22} />
            </div>
            <div className="mode-tag">MODE 02 · HUMAN CHALLENGE</div>
            <h3>
              You guess
              <br />
              machine's number.
            </h3>
            <p>
              Find the hidden number while AI learns to predict whether you'll go high or low.
            </p>
            <div className="mode-preview-bottom">
              <span>CLASSIFICATION MODE</span>
              <ArrowRight size={18} />
            </div>
          </div>
        </div>
      </section>
      <section className="algorithm-ribbon">
        <div>
          <div className="eyebrow">
            <span /> POWERED BY MACHINE LEARNING
          </div>
          <h2>
            Seven algorithms.
            <br />
            <em>One intelligent arena.</em>
          </h2>
        </div>
        <div className="algo-pills">
          {[
            'KNN',
            'Decision Tree',
            'Random Forest',
            'Linear Regression',
            'Ridge',
            'Logistic Regression',
            'SVM',
            'Naive Bayes',
          ].map((x) => (
            <span key={x}>{x}</span>
          ))}
        </div>
      </section>
    </div>
  )
}

function Stat({ value, label, icon: Icon }: any) {
  return (
    <div className="stat-item">
      <span className="stat-icon">
        <Icon size={17} />
      </span>
      <div>
        <b>{value}</b>
        <small>{label}</small>
      </div>
    </div>
  )
}

function ModesPage({
  onStart,
  busy,
  reg,
  setReg,
  cls,
  setCls,
  minInput,
  setMinInput,
  maxInput,
  setMaxInput,
  playerName,
  setPlayerName,
  setupError,
  models,
}: any) {
  const disabled = busy || Boolean(setupError)
  return (
    <div className="page-wrap">
      <SectionHeading
        eyebrow="THE ARENA IS YOURS"
        title="Choose your challenge."
        description="Two game modes. Seven supervised learning algorithms. One question: can you outthink the machine?"
      />
      <div className="settings-panel">
        <div className="settings-title">
          <SlidersIcon />
          <div>
            <b>Game setup</b>
            <small>Customize your number range and player profile</small>
          </div>
        </div>
        <div className="settings-fields">
          <label>
            PLAYER NAME
            <input
              value={playerName}
              onChange={(e) => setPlayerName(e.target.value)}
              maxLength={40}
              placeholder="Player"
            />
          </label>
          <label>
            MINIMUM NUMBER
            <input
              type="number"
              min={1}
              max={99999}
              step={1}
              value={minInput}
              onChange={(e) => setMinInput(e.target.value)}
            />
          </label>
          <label>
            MAXIMUM NUMBER
            <input
              type="number"
              min={2}
              max={100000}
              step={1}
              value={maxInput}
              onChange={(e) => setMaxInput(e.target.value)}
            />
          </label>
        </div>
        {setupError && <div className="inline-error">{setupError}</div>}
      </div>
      <div className="mode-choice-grid">
        <div className="mode-choice-card">
          <div className="choice-top">
            <div className="mode-icon blue">
              <Cpu size={23} />
            </div>
            <span className="mode-number">01 / REGRESSION</span>
          </div>
          <h2>
            Machine guesses
            <br />
            <em>your number.</em>
          </h2>
          <p>
            Think of a number and let the machine find it. Give feedback after every guess while the
            selected regression model predicts the hidden number.
          </p>
          <label className="select-label">
            SELECT REGRESSION ALGORITHM
            <select value={reg} onChange={(e) => setReg(e.target.value)}>
              {(
                models?.regression || [
                  'KNN',
                  'Decision Tree',
                  'Random Forest',
                  'Linear Regression',
                  'Ridge',
                ]
              ).map((a: string) => (
                <option key={a} value={a}>
                  {a}
                </option>
              ))}
            </select>
          </label>
          <div className="selected-description">{regDescriptions[reg]}</div>
          <button
            className="button-primary full"
            disabled={disabled}
            onClick={() => onStart('machine_guesses')}
          >
            {busy ? <LoaderCircle className="spin" size={16} /> : <Play size={16} fill="currentColor" />}{' '}
            Start AI challenge <ArrowRight size={16} />
          </button>
        </div>
        <div className="mode-choice-card purple-card">
          <div className="choice-top">
            <div className="mode-icon purple">
              <User size={23} />
            </div>
            <span className="mode-number">02 / CLASSIFICATION</span>
          </div>
          <h2>
            You guess
            <br />
            <em>machine's number.</em>
          </h2>
          <p>
            The machine hides a number. You try to find it while the selected classifier studies
            your guessing behavior and predicts your next direction.
          </p>
          <label className="select-label">
            SELECT CLASSIFICATION ALGORITHM
            <select value={cls} onChange={(e) => setCls(e.target.value)}>
              {(
                models?.classification || ['Logistic Regression', 'SVM', 'Gaussian Naive Bayes']
              ).map((a: string) => (
                <option key={a} value={a}>
                  {a}
                </option>
              ))}
            </select>
          </label>
          <div className="selected-description">{clsDescriptions[cls]}</div>
          <button
            className="button-primary purple-button full"
            disabled={disabled}
            onClick={() => onStart('human_guesses')}
          >
            {busy ? <LoaderCircle className="spin" size={16} /> : <Play size={16} fill="currentColor" />}{' '}
            Start human challenge <ArrowRight size={16} />
          </button>
        </div>
      </div>
      <div className="fair-play-note">
        <ShieldCheck size={17} />
        <span>
          <b>Fair play, real learning.</b> The ML models make genuine predictions. Game rules
          validate every move, and fallback guesses are clearly identified.
        </span>
      </div>
    </div>
  )
}

function SlidersIcon() {
  return <Activity size={20} />
}

function MachinePage({ game, state, algorithm, busy, onFeedback, onRestart }: any) {
  const done = Boolean(state?.finished)
  const guess = state?.guess
  const attempts = state?.attempts || 1
  const history = state?.history || (guess !== undefined ? [guess] : [])
  const fallbackUsed = Boolean(state?.fallback_used)
  const predictionSource = state?.prediction_source || algorithm

  return (
    <div className="page-wrap game-page">
      <div className="game-topline">
        <span className="eyebrow">
          <span /> LIVE MATCH · MODE 01
        </span>
        <button className="text-link" onClick={onRestart}>
          <RotateCcw size={14} /> Exit game
        </button>
      </div>
      <div className="game-heading">
        <h1>
          The machine is
          <br />
          <em>reading your mind.</em>
        </h1>
        <p>
          Think of a number between <b>{game.minimum}</b> and <b>{game.maximum}</b>. Keep it secret.
          Guide the AI with honest feedback.
        </p>
      </div>
      <div className="play-board">
        <div className="play-board-main">
          <div className="board-label">
            <span className="live-dot" />
            {done ? 'NUMBER FOUND' : busy ? 'COMPUTING NEXT PREDICTION…' : 'AI CURRENT GUESS'}
          </div>
          <div className={`big-guess ${done ? 'success-number' : ''}`}>
            {done ? <Check size={64} /> : busy ? <LoaderCircle className="spin" size={56} /> : guess}
          </div>
          <div className="guess-subtitle">
            {done ? 'The machine cracked your number.' : `Is your number ${guess}?`}
          </div>
          <div className="guess-meta">
            <span>
              <Target size={14} /> ATTEMPT <b>{attempts}</b>
            </span>
            <span>
              <Cpu size={14} /> {algorithm.toUpperCase()}
            </span>
            {!done && (
              <span className={`source-pill ${fallbackUsed ? 'fallback' : ''}`}>
                {fallbackUsed ? 'MIDPOINT FALLBACK' : `ML · RAW ${state?.raw_prediction ?? guess}`}
              </span>
            )}
          </div>
          {!done ? (
            <div className="feedback-actions">
              <button
                disabled={busy}
                onClick={() => onFeedback('LOW')}
                className="feedback-button low"
              >
                <ArrowDown size={18} />
                <span>
                  <b>Too Low</b>
                  <small>Your number is higher</small>
                </span>
              </button>
              <button
                disabled={busy}
                onClick={() => onFeedback('HIGH')}
                className="feedback-button high"
              >
                <ArrowDown size={18} className="rotate-180" />
                <span>
                  <b>Too High</b>
                  <small>Your number is lower</small>
                </span>
              </button>
              <button
                disabled={busy}
                onClick={() => onFeedback('CORRECT')}
                className="feedback-button correct"
              >
                <Check size={18} />
                <span>
                  <b>Correct!</b>
                  <small>You found it</small>
                </span>
              </button>
            </div>
          ) : (
            <button className="button-primary full" onClick={onRestart}>
              Play another round <ArrowRight size={16} />
            </button>
          )}
        </div>
        <aside className="play-board-side">
          <div className="side-stat">
            <small>VALID SEARCH RANGE</small>
            <b>
              {state?.low ?? game.minimum} — {state?.high ?? game.maximum}
            </b>
            <div className="range-track">
              <span
                style={{
                  width: `${Math.max(
                    3,
                    (((state?.high ?? game.maximum) - (state?.low ?? game.minimum) + 1) /
                      (game.maximum - game.minimum + 1)) *
                      100
                  )}%`,
                }}
              />
            </div>
          </div>
          <div className="side-stat">
            <small>SELECTED MODEL · SOURCE: {predictionSource.toUpperCase()}</small>
            <b className="model-name">
              <BrainCircuit size={17} />
              {algorithm}
            </b>
            <p>{regDescriptions[algorithm]}</p>
          </div>
          <div className="side-stat">
            <small>GUESS HISTORY</small>
            <div className="guess-history">
              {history.map((n: number, i: number) => (
                <span key={`${n}-${i}`} className={i === history.length - 1 ? 'latest' : ''}>
                  {n}
                </span>
              ))}
            </div>
          </div>
          <div className="side-note">
            <Sparkles size={16} />
            <span>
              {fallbackUsed
                ? `Raw model output (${state?.raw_prediction}) fell outside [${state?.low}, ${state?.high}] or repeated a prior guess, so a midpoint fallback kept the game valid.`
                : 'Every prediction is constrained by your feedback. If the raw ML output is invalid, a midpoint fallback keeps the game fair.'}
            </span>
          </div>
        </aside>
      </div>
      <div className="game-progress">
        <span>NUMBER CLASH / MACHINE GUESSES</span>
        <span>
          {attempts} {attempts === 1 ? 'GUESS' : 'GUESSES'} MADE
        </span>
      </div>
    </div>
  )
}

function HumanPage({ game, result, value, setValue, busy, onSubmit, onRestart }: any) {
  const done = result?.status === 'finished'
  const rangeLow = result?.low ?? game.minimum
  const rangeHigh = result?.high ?? game.maximum
  const guesses: number[] = result?.guesses || []
  const eventsCount = result?.personal_events_count ?? game.personal_events_count ?? 0
  const sessionsCount = result?.personal_sessions_count ?? game.personal_sessions_count ?? 0
  const reqEvents = result?.required_events ?? game.required_events ?? 50
  const reqSessions = result?.required_sessions ?? game.required_sessions ?? 10

  return (
    <div className="page-wrap game-page">
      <div className="game-topline">
        <span className="eyebrow">
          <span /> LIVE MATCH · MODE 02
        </span>
        <button className="text-link" onClick={onRestart}>
          <RotateCcw size={14} /> Exit game
        </button>
      </div>
      <div className="game-heading">
        <h1>
          Can you beat
          <br />
          <em>the machine?</em>
        </h1>
        <p>
          The AI has selected a secret number between <b>{game.minimum}</b> and <b>{game.maximum}</b>
          . Find it in as few attempts as possible.
        </p>
      </div>
      <div className="play-board human-board">
        <div className="play-board-main">
          <div className="board-label">
            <span className="live-dot" />
            {done ? 'MACHINE NUMBER REVEALED' : 'YOUR MOVE'}
          </div>
          <div className={`big-guess ${done ? 'success-number' : ''}`}>
            {done ? result.secret : '?'}
          </div>
          <div className="guess-subtitle">
            {done ? 'You found the hidden number!' : 'The machine is keeping its number secret.'}
          </div>
          {!done ? (
            <>
              <div className="human-input-row">
                <input
                  type="number"
                  value={value}
                  onChange={(e) => setValue(e.target.value)}
                  min={rangeLow}
                  max={rangeHigh}
                  step={1}
                  placeholder={`Enter ${rangeLow}–${rangeHigh}`}
                  onKeyDown={(e) => e.key === 'Enter' && onSubmit()}
                />
                <button
                  className="button-primary"
                  onClick={onSubmit}
                  disabled={busy || !value}
                >
                  {busy ? <LoaderCircle className="spin" size={16} /> : <Target size={16} />} Guess{' '}
                  <ArrowRight size={16} />
                </button>
              </div>
              {result?.feedback && (
                <div
                  className={`feedback-result ${
                    result.feedback === 'TOO LOW' ? 'is-low' : 'is-high'
                  }`}
                >
                  {result.feedback === 'TOO LOW' ? <ArrowUpIcon /> : <ArrowDown size={17} />}{' '}
                  {result.feedback} —{' '}
                  {result.feedback === 'TOO LOW'
                    ? 'Try a higher number.'
                    : 'Try a lower number.'}
                </div>
              )}
            </>
          ) : (
            <div className="win-banner">
              <Trophy size={19} /> Victory! You beat the machine in {result.attempts} attempts.
            </div>
          )}
          <div className="guess-meta">
            <span>
              <Target size={14} /> ATTEMPTS <b>{result?.attempts ?? 0}</b>
            </span>
            <span>
              <Cpu size={14} /> {game.algorithm.toUpperCase()}
            </span>
          </div>
          {done && (
            <button className="button-primary full" onClick={onRestart}>
              Play another round <ArrowRight size={16} />
            </button>
          )}
        </div>
        <aside className="play-board-side">
          <div className="side-stat">
            <small>YOUR VALID RANGE</small>
            <b>
              {rangeLow} — {rangeHigh}
            </b>
            <div className="range-track">
              <span
                style={{
                  width: `${Math.max(
                    3,
                    ((rangeHigh - rangeLow + 1) / (game.maximum - game.minimum + 1)) * 100
                  )}%`,
                }}
              />
            </div>
          </div>
          <div className="side-stat">
            <small>BEHAVIORAL PREDICTION</small>
            {result?.prediction_available ? (
              <>
                <b className="model-name">
                  <BrainCircuit size={17} />
                  {result.ai_prediction === 'UPPER_HALF' ? 'Upper half' : 'Lower half'}
                </b>
                <p>
                  Model confidence: {result.ai_confidence ?? '—'}% ·{' '}
                  {result.ai_correct === true
                    ? 'Matched your move'
                    : result.ai_correct === false
                      ? 'Missed your move'
                      : 'Evaluated'}
                </p>
              </>
            ) : (
              <>
                <b className="model-name muted">
                  <Activity size={17} /> Collecting player data ({eventsCount}/{reqEvents} ·{' '}
                  {sessionsCount}/{reqSessions} sessions)
                </b>
                <p>
                  {result?.fallback_reason ||
                    `Personalized prediction activates after ${reqEvents} labeled decisions across ${reqSessions} sessions for ${game.player_name || 'Player'}.`}
                </p>
              </>
            )}
          </div>
          {guesses.length > 0 && (
            <div className="side-stat">
              <small>YOUR GUESS HISTORY</small>
              <div className="guess-history">
                {guesses.map((n: number, i: number) => (
                  <span key={`${n}-${i}`} className={i === guesses.length - 1 ? 'latest' : ''}>
                    {n}
                  </span>
                ))}
              </div>
            </div>
          )}
          <div className="side-stat">
            <small>SELECTED CLASSIFIER</small>
            <b className="model-name">{game.algorithm}</b>
            <p>{clsDescriptions[game.algorithm]}</p>
          </div>
          <div className="side-note">
            <Lightbulb size={16} />
            <span>
              The AI predicts your likely next direction before seeing your next guess. It learns
              only when genuine historical player decisions exist.
            </span>
          </div>
        </aside>
      </div>
    </div>
  )
}

function DashboardPage({
  models,
  dashboard,
  healthInfo,
  regMetrics,
  clsMetrics,
  onRefresh,
  onRetrain,
  retrainBusy,
  retrainMessage,
}: any) {
  const trialCount = models?.benchmark?.sample_count ?? 40
  const predStats = dashboard?.prediction_stats
  const liveData = dashboard?.live_training_data
  const datasetInfo = models?.dataset_info
  const modelRuns: any[] = dashboard?.model_runs || []
  const regFi = models?.feature_importance?.reg || {}
  const clsFi = models?.feature_importance?.cls || {}

  return (
    <div className="page-wrap">
      <SectionHeading
        eyebrow="THE MACHINE ROOM"
        title="The intelligence lab."
        description="A transparent look inside the models powering Number Clash. Every metric below is computed from held-out session splits and real logged predictions."
      />
      <div className="dashboard-toolbar">
        <div className="status-chip">
          <span className="live-dot" />
          {models?.training?.trained ? 'MODELS TRAINED' : 'INITIALIZING MODELS'}
          {healthInfo?.database?.backend ? ` · DB: ${healthInfo.database.backend.toUpperCase()}` : ''}
        </div>
        <div className="toolbar-actions">
          <button className="button-secondary compact" onClick={onRefresh}>
            <RotateCcw size={14} /> Refresh
          </button>
          <button
            className="button-primary compact"
            disabled={retrainBusy}
            onClick={onRetrain}
          >
            {retrainBusy ? <LoaderCircle className="spin" size={15} /> : <Zap size={15} />} Retrain
            all models
          </button>
        </div>
      </div>
      {retrainMessage && (
        <div className="notice success-notice">
          <Check size={16} />
          <span>{retrainMessage}</span>
        </div>
      )}
      <div className="dashboard-stats">
        <Stat value={dashboard?.total_games ?? 0} label="TOTAL GAMES" icon={Gamepad2} />
        <Stat
          value={models?.training?.reg_rows?.toLocaleString() ?? '—'}
          label="REGRESSION ROWS"
          icon={Activity}
        />
        <Stat
          value={models?.training?.cls_rows?.toLocaleString() ?? '—'}
          label="CLASSIFICATION ROWS"
          icon={Layers3}
        />
        <Stat value="8" label="TRAINED ESTIMATORS" icon={BrainCircuit} />
      </div>

      <div className="dashboard-section">
        <div className="section-top">
          <div>
            <div className="eyebrow">
              <span /> REGRESSION MODELS
            </div>
            <h2>Predicting the hidden number.</h2>
          </div>
          <span className="task-badge blue-badge">REGRESSION · 5 MODELS</span>
        </div>
        <div className="chart-grid">
          <div className="chart-card">
            <div className="chart-title">
              <b>Mean absolute error</b>
              <small>Lower is better · average number distance</small>
            </div>
            <ResponsiveContainer width="100%" height={260}>
              <BarChart data={regMetrics} margin={{ top: 10, right: 8, left: -15, bottom: 25 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#23314a" />
                <XAxis
                  dataKey="name"
                  tick={{ fill: '#94a3b8', fontSize: 10 }}
                  angle={-18}
                  textAnchor="end"
                  interval={0}
                />
                <YAxis tick={{ fill: '#94a3b8', fontSize: 11 }} />
                <Tooltip
                  contentStyle={{
                    background: '#111d32',
                    border: '1px solid #2b3b56',
                    borderRadius: 12,
                    color: '#fff',
                  }}
                />
                <Bar dataKey="MAE" fill="#35b9e8" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div className="chart-card">
            <div className="chart-title">
              <b>Root mean squared error</b>
              <small>Lower is better · penalizes larger errors</small>
            </div>
            <ResponsiveContainer width="100%" height={260}>
              <BarChart data={regMetrics} margin={{ top: 10, right: 8, left: -15, bottom: 25 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#23314a" />
                <XAxis
                  dataKey="name"
                  tick={{ fill: '#94a3b8', fontSize: 10 }}
                  angle={-18}
                  textAnchor="end"
                  interval={0}
                />
                <YAxis tick={{ fill: '#94a3b8', fontSize: 11 }} />
                <Tooltip
                  contentStyle={{
                    background: '#111d32',
                    border: '1px solid #2b3b56',
                    borderRadius: 12,
                    color: '#fff',
                  }}
                />
                <Bar dataKey="RMSE" fill="#8b7cf6" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
        <div className="metrics-table">
          <div className="table-head">
            <span>REGRESSION ALGORITHM</span>
            <span>TEST MAE (TRAIN)</span>
            <span>RMSE</span>
            <span>R² SCORE</span>
            <span>EXACT RATE</span>
          </div>
          {Object.entries(models?.metrics?.reg || {}).map(([name, m]: any) => (
            <div className="table-row" key={name}>
              <b>{name}</b>
              <span>
                {m.mae} {m.train_mae !== undefined ? `(${m.train_mae})` : ''}
              </span>
              <span>{m.rmse}</span>
              <span>{m.r2}</span>
              <span>{m.exact_rate}%</span>
            </div>
          ))}
        </div>
      </div>

      <div className="dashboard-section">
        <div className="section-top">
          <div>
            <div className="eyebrow">
              <span /> STRATEGY BENCHMARK
            </div>
            <h2>Learned models vs binary search.</h2>
          </div>
          <span className="task-badge blue-badge">SAME SECRET NUMBERS · {trialCount} TRIALS</span>
        </div>
        <div className="chart-card">
          <div className="chart-title">
            <b>Average attempts to find the number</b>
            <small>
              Lower is better · same deterministic secret-number set for every strategy
            </small>
          </div>
          <ResponsiveContainer width="100%" height={270}>
            <BarChart
              data={Object.entries(models?.benchmark?.average_attempts || {}).map(([name, value]) => ({
                name,
                Attempts: value,
              }))}
              margin={{ top: 10, right: 12, left: -12, bottom: 35 }}
            >
              <CartesianGrid strokeDasharray="3 3" stroke="#23314a" />
              <XAxis
                dataKey="name"
                tick={{ fill: '#94a3b8', fontSize: 10 }}
                angle={-16}
                textAnchor="end"
                interval={0}
              />
              <YAxis tick={{ fill: '#94a3b8', fontSize: 11 }} />
              <Tooltip
                contentStyle={{
                  background: '#111d32',
                  border: '1px solid #2b3b56',
                  borderRadius: 12,
                  color: '#fff',
                }}
              />
              <Bar dataKey="Attempts" fill="#35b9e8" radius={[6, 6, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div className="dashboard-section">
        <div className="section-top">
          <div>
            <div className="eyebrow">
              <span /> CLASSIFICATION MODELS
            </div>
            <h2>Reading the player's next move.</h2>
          </div>
          <span className="task-badge purple-badge">CLASSIFICATION · 3 MODELS</span>
        </div>
        <div className="chart-grid">
          <div className="chart-card">
            <div className="chart-title">
              <b>Classification accuracy</b>
              <small>Correct direction predictions on holdout data</small>
            </div>
            <ResponsiveContainer width="100%" height={250}>
              <BarChart data={clsMetrics} margin={{ top: 10, right: 8, left: -15, bottom: 10 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#23314a" />
                <XAxis dataKey="name" tick={{ fill: '#94a3b8', fontSize: 10 }} />
                <YAxis domain={[0, 100]} tick={{ fill: '#94a3b8', fontSize: 11 }} />
                <Tooltip
                  contentStyle={{
                    background: '#111d32',
                    border: '1px solid #2b3b56',
                    borderRadius: 12,
                    color: '#fff',
                  }}
                />
                <Bar dataKey="Accuracy" fill="#a78bfa" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div className="chart-card">
            <div className="chart-title">
              <b>F1 score</b>
              <small>Balance of precision and recall</small>
            </div>
            <ResponsiveContainer width="100%" height={250}>
              <BarChart data={clsMetrics} margin={{ top: 10, right: 8, left: -15, bottom: 10 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#23314a" />
                <XAxis dataKey="name" tick={{ fill: '#94a3b8', fontSize: 10 }} />
                <YAxis domain={[0, 100]} tick={{ fill: '#94a3b8', fontSize: 11 }} />
                <Tooltip
                  contentStyle={{
                    background: '#111d32',
                    border: '1px solid #2b3b56',
                    borderRadius: 12,
                    color: '#fff',
                  }}
                />
                <Bar dataKey="F1" fill="#35b9e8" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
        <div className="metrics-table">
          <div className="table-head cls-head">
            <span>CLASSIFIER</span>
            <span>TEST ACC (TRAIN)</span>
            <span>PRECISION</span>
            <span>RECALL</span>
            <span>F1</span>
          </div>
          {Object.entries(models?.metrics?.cls || {}).map(([name, m]: any) => (
            <div className="table-row cls-row" key={name}>
              <b>{name}</b>
              <span>
                {m.accuracy}% {m.train_accuracy !== undefined ? `(${m.train_accuracy}%)` : ''}
              </span>
              <span>{m.precision}</span>
              <span>{m.recall}</span>
              <span>{m.f1}</span>
            </div>
          ))}
        </div>
      </div>

      <div className="chart-grid">
        {Object.entries(models?.metrics?.cls || {}).map(([name, m]: any) => (
          <div className="chart-card" key={name}>
            <div className="chart-title">
              <b>{name} · confusion matrix</b>
              <small>Rows = actual · columns = predicted · [LOWER, UPPER]</small>
            </div>
            <div className="confusion-grid">
              <span>TN</span>
              <b>{m.confusion_matrix?.[0]?.[0] ?? 0}</b>
              <span>FP</span>
              <b>{m.confusion_matrix?.[0]?.[1] ?? 0}</b>
              <span>FN</span>
              <b>{m.confusion_matrix?.[1]?.[0] ?? 0}</b>
              <span>TP</span>
              <b>{m.confusion_matrix?.[1]?.[1] ?? 0}</b>
            </div>
          </div>
        ))}
      </div>

      <div className="dashboard-section">
        <div className="section-top">
          <div>
            <div className="eyebrow">
              <span /> FEATURE IMPORTANCE &amp; LIVE TELEMETRY
            </div>
            <h2>What drives the predictions.</h2>
          </div>
          <span className="task-badge blue-badge">8 FEATURES · GENUINE WEIGHTS</span>
        </div>
        <div className="fi-grid">
          {[...Object.entries(regFi), ...Object.entries(clsFi)].map(([name, info]: any) => (
            <div className="chart-card" key={name}>
              <div className="chart-title">
                <b>{name}</b>
                <small>{info.method}</small>
              </div>
              {info.supported ? (
                info.features.slice(0, 5).map((f: any) => (
                  <div className="fi-row" key={f.feature}>
                    <span>{f.feature}</span>
                    <div className="fi-bar-track">
                      <div className="fi-bar-fill" style={{ width: `${Math.min(100, f.importance)}%` }} />
                    </div>
                    <b>{f.importance}%</b>
                  </div>
                ))
              ) : (
                <p className="fi-empty">
                  Native split or coefficient importance is not exposed for {name}.
                </p>
              )}
            </div>
          ))}
        </div>
      </div>

      <div className="dashboard-section">
        <div className="section-top">
          <div>
            <div className="eyebrow">
              <span /> LIVE PREDICTION STATISTICS &amp; TRAINING DATASET
            </div>
            <h2>Real gameplay &amp; training runs.</h2>
          </div>
          <span className="task-badge purple-badge">DATABASE PERSISTED</span>
        </div>
        <div className="dashboard-stats">
          <Stat
            value={predStats?.total_regression_predictions ?? 0}
            label="LOGGED ML GUESSES"
            icon={Cpu}
          />
          <Stat
            value={predStats?.fallback_predictions ?? 0}
            label="FALLBACK GUESSES"
            icon={ShieldCheck}
          />
          <Stat
            value={liveData ? `${liveData.events} / ${liveData.sessions}s` : '0'}
            label="LIVE DECISIONS / SESSIONS"
            icon={User}
          />
          <Stat
            value={
              predStats?.personalized_cls_accuracy != null
                ? `${predStats.personalized_cls_accuracy}%`
                : 'Awaiting data'
            }
            label="PERSONAL CLS ACCURACY"
            icon={Target}
          />
        </div>

        <div className="training-info">
          <div>
            <small>REGRESSION SPLIT</small>
            <b>
              {datasetInfo?.reg_train_rows?.toLocaleString() ?? '—'} train /{' '}
              {datasetInfo?.reg_test_rows?.toLocaleString() ?? '—'} holdout
            </b>
          </div>
          <div>
            <small>CLASSIFICATION SPLIT</small>
            <b>
              {datasetInfo?.cls_train_rows?.toLocaleString() ?? '—'} train /{' '}
              {datasetInfo?.cls_test_rows?.toLocaleString() ?? '—'} holdout
            </b>
          </div>
          <div>
            <small>FEATURES &amp; SEED</small>
            <b>
              {datasetInfo?.reg_features?.length ?? 8} features · seed {models?.training?.seed ?? 42}
            </b>
          </div>
        </div>

        {modelRuns.length > 0 && (
          <div className="metrics-table">
            <div className="table-head">
              <span>TRAINING RUN</span>
              <span>SEED / GAMES</span>
              <span>ROWS (REG / CLS)</span>
              <span>BEST REG MAE</span>
              <span>BEST CLS ACC</span>
            </div>
            {modelRuns.map((r: any) => (
              <div className="table-row" key={r.id}>
                <b>{r.is_retrain ? 'Manual retrain' : 'Initial fit'}</b>
                <span>
                  #{r.seed} · {r.games}
                </span>
                <span>
                  {r.reg_rows} / {r.cls_rows}
                </span>
                <span>
                  {r.best_reg_model} ({r.best_reg_mae})
                </span>
                <span>
                  {r.best_cls_model} ({r.best_cls_accuracy}%)
                </span>
              </div>
            ))}
          </div>
        )}
      </div>

      <div className="model-footnote">
        <ShieldCheck size={17} />
        <span>
          <b>Research transparency:</b> Metrics come from reproducible synthetic game sessions split
          by session ID. They describe performance on the generated test distribution, not guaranteed
          performance against an individual human. Actual-player records are stored separately.
          This project contains seven algorithm families and eight fitted estimator variants (Linear
          Regression and Ridge are separate estimators).
        </span>
      </div>
      <div className="training-info">
        <div>
          <small>LAST TRAINED</small>
          <b>
            {models?.training?.trained_at
              ? new Date(models.training.trained_at).toLocaleString()
              : 'Not trained'}
          </b>
        </div>
        <div>
          <small>RANDOM SEED</small>
          <b>{models?.training?.seed ?? '—'}</b>
        </div>
        <div>
          <small>TEST STRATEGY</small>
          <b>{models?.training?.split_strategy ?? 'Group holdout · 22%'}</b>
        </div>
      </div>
    </div>
  )
}

function HistoryPage({ history, onRefresh }: any) {
  return (
    <div className="page-wrap">
      <SectionHeading
        eyebrow="YOUR MATCH RECORD"
        title="The history books."
        description="Every completed challenge is recorded. Review your attempts, selected models, and progress over time."
      />
      <div className="history-toolbar">
        <span>{history.length} recorded sessions</span>
        <button className="button-secondary compact" onClick={onRefresh}>
          <RotateCcw size={14} /> Refresh history
        </button>
      </div>
      <div className="history-table-wrap">
        <div className="history-table-head">
          <span>GAME</span>
          <span>MODE</span>
          <span>ALGORITHM</span>
          <span>ATTEMPTS</span>
          <span>STATUS</span>
          <span>DATE</span>
        </div>
        {history.length ? (
          history.map((g: any) => (
            <div className="history-row" key={g.id}>
              <b>
                #{g.id.slice(0, 7).toUpperCase()}
                {g.player_name ? ` · ${g.player_name}` : ''}
              </b>
              <span>{g.mode === 'machine_guesses' ? 'AI guesses' : 'You guess'}</span>
              <span>
                {g.algorithm} ({g.minimum ?? 1}–{g.maximum ?? 100})
              </span>
              <span>{g.attempts}</span>
              <span>
                <i className={`status-pill ${g.status}`}>{g.status}</i>
              </span>
              <span>{g.created_at ? new Date(g.created_at).toLocaleDateString() : '—'}</span>
            </div>
          ))
        ) : (
          <div className="empty-state">
            <History size={30} />
            <b>No games recorded yet.</b>
            <p>Play your first round and your match history will appear here.</p>
          </div>
        )}
      </div>
    </div>
  )
}

function AlgorithmsPage({ models }: any) {
  const items = [
    ...Object.entries(regDescriptions).map(([name, desc]) => ({
      name,
      desc,
      type: 'REGRESSION',
      purpose: 'Predicts a numerical secret-number candidate.',
      metric: models?.metrics?.reg?.[name],
    })),
    ...Object.entries(clsDescriptions).map(([name, desc]) => ({
      name,
      desc,
      type: 'CLASSIFICATION',
      purpose: 'Predicts the next human guessing direction.',
      metric: models?.metrics?.cls?.[name],
    })),
  ]
  return (
    <div className="page-wrap">
      <SectionHeading
        eyebrow="INSIDE THE ENGINE"
        title="Meet the algorithms."
        description="Seven algorithm families (eight fitted estimators), two prediction tasks. Explore what each model learns and how its performance is measured."
      />
      <div className="algorithm-grid">
        {items.map((a, i) => (
          <div className="algorithm-card" key={a.name}>
            <div className="algorithm-card-top">
              <span className={a.type === 'REGRESSION' ? 'algo-type reg' : 'algo-type cls'}>
                {a.type}
              </span>
              <span className="algo-index">0{i + 1}</span>
            </div>
            <h3>{a.name}</h3>
            <p>{a.desc}</p>
            <div className="algorithm-purpose">
              <small>WHAT IT PREDICTS</small>
              <span>{a.purpose}</span>
            </div>
            <div className="algorithm-metric">
              <small>HOLDOUT EVALUATION</small>
              {a.metric ? (
                a.type === 'REGRESSION' ? (
                  <>
                    <b>
                      MAE {a.metric.mae} · RMSE {a.metric.rmse}
                    </b>
                    <span>
                      R² {a.metric.r2} · exact {a.metric.exact_rate}%
                    </span>
                  </>
                ) : (
                  <>
                    <b>Accuracy {a.metric.accuracy}%</b>
                    <span>
                      Precision {a.metric.precision} · Recall {a.metric.recall} · F1 {a.metric.f1}
                    </span>
                  </>
                )
              ) : (
                <span>Training metrics loading…</span>
              )}
            </div>
          </div>
        ))}
      </div>
      <div className="model-footnote">
        <Lightbulb size={17} />
        <span>
          Linear Regression and Ridge are both shown as separate model variants, so the application
          trains five regression estimators and three classifiers (eight estimators in total).
        </span>
      </div>
    </div>
  )
}

function LearnPage() {
  const steps = [
    [
      '01',
      'Collect game states',
      'Each valid round produces a state record: current interval, prior guesses, feedback, and attempt count.',
    ],
    [
      '02',
      'Create labeled examples',
      'Regression labels are the secret number. Classification labels are the next human guess direction: LOWER_HALF or UPPER_HALF.',
    ],
    [
      '03',
      'Train the models',
      'Scikit-learn fits each estimator on a training subset. Scaling is included in model pipelines where distance or scale matters.',
    ],
    [
      '04',
      'Test on unseen sessions',
      'Whole game sessions are held out so near-duplicate states from the same game do not leak across the split.',
    ],
    [
      '05',
      'Make constrained predictions',
      'The selected model predicts a candidate. Game rules validate the candidate and use a documented midpoint fallback if necessary.',
    ],
    [
      '06',
      'Expand and retrain',
      'New labeled player decisions are stored. Once enough decisions exist, personalized classification activates; baseline retraining updates artifacts cleanly.',
    ],
  ]
  return (
    <div className="page-wrap">
      <SectionHeading
        eyebrow="THE SCIENCE BEHIND THE GAME"
        title="How the machine learns."
        description="A plain-language walkthrough of the supervised learning pipeline behind Number Clash."
      />
      <div className="learn-intro">
        <div className="learn-symbol">
          <BrainCircuit size={42} />
        </div>
        <div>
          <div className="eyebrow">
            <span /> SUPERVISED MACHINE LEARNING
          </div>
          <h2>
            Learn from examples.
            <br />
            <em>Predict what comes next.</em>
          </h2>
          <p>
            Supervised learning trains a model on examples where the correct answer is already
            known. The model learns a mapping from input features to a target label or number.
          </p>
        </div>
      </div>
      <div className="learn-steps">
        {steps.map(([n, title, desc]) => (
          <div className="learn-step" key={n}>
            <div className="step-number">{n}</div>
            <div>
              <h3>{title}</h3>
              <p>{desc}</p>
            </div>
          </div>
        ))}
      </div>
      <div className="learn-callout">
        <b>Important distinction</b>
        <p>
          Regression predicts a number. Classification predicts a category. Number Clash uses
          regression for the machine's candidate secret-number prediction and classification for the
          player's next-guess direction.
        </p>
      </div>
      <div className="learn-compare">
        <div>
          <span className="task-badge blue-badge">REGRESSION</span>
          <h3>What number?</h3>
          <p>Target: actual_secret_number</p>
          <code>17.4 → rounded and range-checked</code>
        </div>
        <div>
          <span className="task-badge purple-badge">CLASSIFICATION</span>
          <h3>Which direction?</h3>
          <p>Target: next_guess_direction</p>
          <code>UPPER_HALF / LOWER_HALF</code>
        </div>
      </div>
    </div>
  )
}

function ArrowUpIcon() {
  return <ArrowRight size={17} className="rotate-minus-90" />
}

export default App
