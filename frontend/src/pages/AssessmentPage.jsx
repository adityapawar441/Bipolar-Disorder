import { useEffect, useRef, useState } from 'react';
import { ArrowLeft, ArrowRight, Check, LoaderCircle, RotateCw } from 'lucide-react';
import api, { messageFor } from '../api/client';

const steps = ['Mood & sleep', 'Energy & behaviour', 'Context', 'Review'];
const models = {
  xgboost: 'XGBoost',
  decision_tree: 'Decision tree',
  random_forest: 'Random forest',
  svm: 'Support vector machine',
  logistic_regression: 'Logistic regression',
};
const yesNo = [
  { value: 0, label: 'No' },
  { value: 1, label: 'Yes' },
];

export default function AssessmentPage({ draft, setDraft, onComplete }) {
  const [catalog, setCatalog] = useState(null);
  const [loadError, setLoadError] = useState('');
  const [attempt, setAttempt] = useState(0);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const request = useRef(null);
  const stepHeading = useRef(null);
  const { answers, model, journal, step } = draft;

  useEffect(() => {
    const controller = new AbortController();
    api
      .get('/ml/questions', { signal: controller.signal })
      .then(({ data }) => {
        const ids = new Set(data.questions?.map((q) => q.id));
        if (
          !Array.isArray(data.questions) ||
          ids.size !== 16 ||
          data.feature_keys?.length !== 16 ||
          !data.feature_keys.every((key) => ids.has(key)) ||
          data.questions.filter((q) => q.section === 'symptoms').length !== 13
        )
          throw new Error('Incomplete questionnaire');
        setCatalog(data);
      })
      .catch((err) => {
        if (!controller.signal.aborted)
          setLoadError(messageFor(err, 'The questionnaire could not be loaded. Retry to start screening.'));
      });
    return () => controller.abort();
  }, [attempt]);
  useEffect(() => () => request.current?.abort(), []);

  function update(values) {
    setDraft((current) => ({ ...current, ...values }));
  }
  function move(next) {
    update({ step: next });
    setError('');
    requestAnimationFrame(() => {
      stepHeading.current?.focus({ preventScroll: true });
      stepHeading.current?.scrollIntoView({ block: 'start' });
    });
  }

  const symptoms = catalog?.questions.filter((q) => q.section === 'symptoms') || [];
  const context = catalog?.questions.filter((q) => q.section !== 'symptoms') || [];
  const groups = [symptoms.slice(0, 7), symptoms.slice(7), context];
  const totalAnswered = catalog?.feature_keys.filter((key) => answers[key] !== undefined).length || 0;

  async function submit(event) {
    event.preventDefault();
    if (!catalog || busy) return;
    if (step < 3) {
      move(step + 1);
      return;
    }
    if (totalAnswered !== 16) {
      move(groups.findIndex((group) => group.some((q) => answers[q.id] === undefined)));
      setError('Complete every question before generating a result.');
      return;
    }
    request.current = new AbortController();
    setBusy(true);
    setError('');
    try {
      const { data } = await api.post(
        '/ml/predict',
        { responses: answers, model_key: model, journal_text: journal.trim() || null },
        { signal: request.current.signal }
      );
      if (!request.current.signal.aborted) onComplete(data);
    } catch (err) {
      if (!request.current.signal.aborted) {
        setError(messageFor(err, 'The result could not be generated. Your answers are still here.'));
        setBusy(false);
      }
    }
  }

  return (
    <div className="screen-page questionnaire">
      <header className="screen-heading">
        <h1>Mood Disorder Questionnaire</h1>
        <p>
          Think about periods across your lifetime when you felt or acted differently from your usual self.
        </p>
      </header>
      {!catalog ? (
        <div className="screen-notice">
          {loadError ? (
            <>
              <p role="alert">{loadError}</p>
              <button
                className="screen-secondary"
                type="button"
                onClick={() => {
                  setLoadError('');
                  setAttempt(attempt + 1);
                }}
              >
                <RotateCw size={16} /> Retry questionnaire
              </button>
            </>
          ) : (
            <p role="status">Loading questions…</p>
          )}
        </div>
      ) : (
        <div className="screen-layout">
          <aside className="screen-outline" aria-label="Questionnaire progress">
            <p className="screen-kicker">Your progress</p>
            <ol>
              {steps.map((name, index) => (
                <li key={name} aria-current={step === index ? 'step' : undefined}>
                  <span className="step-index" aria-hidden="true">
                    {index < step ? <Check size={14} /> : index + 1}
                  </span>
                  {name}
                </li>
              ))}
            </ol>
            <progress max="16" value={totalAnswered} aria-label="Questions answered" />
            <p className="screen-small">{totalAnswered} of 16 answered</p>
          </aside>
          <form key={step} className="screen-form" onSubmit={submit}>
            <p className="screen-kicker">Step {step + 1} of 4</p>
            <h2 tabIndex={-1} ref={stepHeading}>
              {steps[step]}
            </h2>
            {step < 3 ? (
              <>
                <p className="step-help">
                  {step === 2
                    ? 'Consider whether symptoms happened together, how they affected daily life and your family history.'
                    : 'During such a period, did you experience the following?'}
                </p>
                {groups[step].map((q) => (
                  <fieldset className="question-row" key={q.id}>
                    <legend>
                      <span className="question-number">{String(q.number).padStart(2, '0')}</span>
                      <span>{q.question}</span>
                    </legend>
                    <div className="choice-list">
                      {(q.options || yesNo).map(({ value, label }) => (
                        <label
                          key={value}
                          className={'screen-choice' + (answers[q.id] === value ? ' chosen' : '')}
                        >
                          <input
                            required
                            type="radio"
                            name={q.id}
                            value={value}
                            checked={answers[q.id] === value}
                            onChange={() =>
                              setDraft((current) => ({
                                ...current,
                                answers: { ...current.answers, [q.id]: value },
                              }))
                            }
                          />
                          {label}
                        </label>
                      ))}
                    </div>
                  </fieldset>
                ))}
              </>
            ) : (
              <>
                <p className="step-help">
                  You answered {totalAnswered} questions. Choose a screening model and add a reflection if you
                  wish.
                </p>
                <div className="input-block">
                  <label htmlFor="classifier">Screening model</label>
                  <select id="classifier" value={model} onChange={(e) => update({ model: e.target.value })}>
                    {Object.entries(models).map(([key, label]) => (
                      <option key={key} value={key}>
                        {label}
                      </option>
                    ))}
                  </select>
                </div>
                <div className="input-block">
                  <label htmlFor="journal">
                    Journal reflection <span>Optional</span>
                  </label>
                  <textarea
                    id="journal"
                    rows="5"
                    maxLength={10000}
                    value={journal}
                    onChange={(e) => update({ journal: e.target.value })}
                    placeholder="Describe a change in mood, sleep or energy…"
                  />
                  <p className="screen-small">
                    Journal language is analysed separately from your screening score.
                  </p>
                </div>
                <p className="screen-notice">
                  This research screening cannot diagnose bipolar disorder. You can review the result before
                  deciding whether to save it.
                </p>
              </>
            )}
            {error && (
              <p role="alert" className="screen-error">
                {error}
              </p>
            )}
            <div className="screen-actions">
              {step > 0 && (
                <button
                  type="button"
                  className="screen-secondary"
                  disabled={busy}
                  onClick={() => move(step - 1)}
                >
                  <ArrowLeft size={16} /> Back
                </button>
              )}
              <button type="submit" className="screen-primary" disabled={busy} aria-busy={busy}>
                {busy ? 'Generating your result…' : step === 3 ? 'View screening result' : 'Continue'}{' '}
                {busy ? <LoaderCircle size={16} aria-hidden="true" /> : <ArrowRight size={16} aria-hidden="true" />}
              </button>
            </div>
          </form>
        </div>
      )}
    </div>
  );
}
