import { useState } from 'react';
import { ArrowRight, Bookmark, Check, LoaderCircle, Printer } from 'lucide-react';
import { useAuth } from '../context/session';
import { messageFor } from '../api/client';

export default function ResultPage({ screen, onSaved, onRetake, onRequireLogin }) {
  const { user, loading, request, sessionError } = useAuth();
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState('');
  const { result, journal, saved } = screen;
  const status = result.clinical_mdq_status;
  const percentage = (100 * result.risk_score).toFixed(1);
  const impairment = ['None', 'Minor', 'Moderate', 'Serious'][status.impairment_level];

  async function save() {
    if (!user) {
      onRequireLogin();
      return;
    }
    if (saving || saved) return;
    setSaving(true);
    setError('');
    try {
      await request({ method: 'post', url: '/assessments/', data: { save_token: result.save_token } });
      onSaved();
    } catch (err) {
      setError(messageFor(err, 'Your result could not be saved. Try again.'));
    } finally {
      setSaving(false);
    }
  }

  return (
    <article className="screen-page result-page">
      <header className="screen-heading">
        <h1>Your screening result</h1>
        <p>A summary of your questionnaire responses and the selected model.</p>
      </header>
      <div className="result-band">
        <div>
          <h2>{result.risk_indicator}</h2>
          {(result.indicator_reasons || ['This indicator uses the model score and questionnaire criteria.']).map(
            (reason) => <p key={reason}>{reason}</p>
          )}
        </div>
        <div className="score-block">
          <span>Model score</span>
          <strong>
            {percentage}
            <small>%</small>
          </strong>
          <span>{result.model_name}</span>
        </div>
      </div>
      <section className="result-section">
        <h2>Questionnaire criteria</h2>
        <p>
          The MDQ screening criteria were <strong>{status.is_positive_screen ? 'met' : 'not met'}</strong> by
          these answers.
        </p>
        <dl className="fact-list">
          <div>
            <dt>Symptoms reported</dt>
            <dd>{result.symptom_count} of 13</dd>
          </div>
          <div>
            <dt>Symptoms in the same period</dt>
            <dd>{status.co_occurrence ? 'Yes' : 'No'}</dd>
          </div>
          <div>
            <dt>Impact on everyday life</dt>
            <dd>{impairment}</dd>
          </div>
        </dl>
      </section>
      {result.sentiment_analysis?.has_journal && (
        <section className="result-section">
          <h2>Journal reflection</h2>
          <blockquote>{journal}</blockquote>
          <p>
            {result.sentiment_analysis.sentiment_label}. {result.sentiment_analysis.summary}
          </p>
        </section>
      )}
      <p className="screen-notice">
        {result.disclaimer ||
          'This research screening cannot diagnose a condition. A qualified clinician can interpret your responses in context.'}
      </p>
      <div className="screen-actions no-print">
        <button
          type="button"
          className="screen-primary"
          onClick={save}
          disabled={saved || saving || loading || sessionError}
          aria-busy={saving}
        >
          {saved ? <Check size={16} aria-hidden="true" /> : saving ? <LoaderCircle size={16} aria-hidden="true" /> : <Bookmark size={16} aria-hidden="true" />}
          {saved
            ? 'Saved to history'
            : saving
              ? 'Saving…'
              : sessionError
                ? 'Reconnect to save'
                : !user
                  ? 'Sign in to save'
                  : 'Save to history'}
        </button>
        <a href="#explanation" className="screen-secondary">
          Explore explanation <ArrowRight size={16} />
        </a>
        <button className="screen-text" type="button" onClick={() => window.print()}>
          <Printer size={16} /> Print result
        </button>
      </div>
      {error && (
        <p role="alert" className="screen-error">
          {error}
        </p>
      )}
      <div className="screen-actions no-print">
        <a href="#history" className="screen-text">
          View history
        </a>
        <button type="button" className="screen-text" onClick={onRetake}>
          Start a new screening
        </button>
      </div>
    </article>
  );
}
