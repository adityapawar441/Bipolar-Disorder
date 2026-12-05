import { useEffect, useState } from 'react';
import { Area, AreaChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { ArrowRight, ChevronDown, ChevronLeft, ChevronRight } from 'lucide-react';
import { useAuth } from '../context/session';
import { messageFor } from '../api/client';

const pageSize = 20;
const dateFormat = new Intl.DateTimeFormat(undefined, { dateStyle: 'medium', timeStyle: 'short' });
function localDate(iso) {
  return dateFormat.format(new Date(/(?:Z|[+-]\d\d:\d\d)$/i.test(iso) ? iso : iso + 'Z'));
}
function modelName(key) {
  return key === 'svm' ? 'SVM' : key === 'xgboost' ? 'XGBoost' : key.replaceAll('_', ' ');
}

function SavedDetail({ id }) {
  const { request } = useAuth();
  const [detail, setDetail] = useState(null);
  const [error, setError] = useState('');
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    request({ method: 'get', url: '/assessments/' + id, signal: controller.signal })
      .then(({ data }) => {
        if (!controller.signal.aborted) setDetail(data);
      })
      .catch((err) => {
        if (!controller.signal.aborted) setError(messageFor(err, 'This saved record could not be opened.'));
      });
    return () => controller.abort();
  }, [request, id, attempt]);
  if (error)
    return (
      <p role="alert" className="screen-error">
        {error}{' '}
        <button
          className="screen-text"
          type="button"
          onClick={() => {
            setError('');
            setAttempt(attempt + 1);
          }}
        >
          Retry
        </button>
      </p>
    );
  if (!detail) return <p role="status">Opening saved screening…</p>;
  return (
    <div className="history-detail">
      <h3>Saved screening</h3>
      <p>{localDate(detail.created_at)}</p>
      <dl className="fact-list">
        <div>
          <dt>Shared symptom period</dt>
          <dd>{detail.co_occurrence ? 'Yes' : 'No'}</dd>
        </div>
        <div>
          <dt>Reported impact</dt>
          <dd>{['None', 'Minor', 'Moderate', 'Serious'][detail.impairment_level]}</dd>
        </div>
        <div>
          <dt>Family history</dt>
          <dd>{detail.family_history ? 'Yes' : 'No'}</dd>
        </div>
      </dl>
      {detail.journal_text && (
        <>
          <h4>Journal reflection</h4>
          <blockquote>{detail.journal_text}</blockquote>
          {detail.journal_sentiment?.summary && <p>{detail.journal_sentiment.summary}</p>}
        </>
      )}
      {detail.shap_summary?.top_drivers?.length > 0 && (
        <>
          <h4>Top model contributions</h4>
          <p>{detail.shap_summary.top_drivers.join(', ')}</p>
        </>
      )}
    </div>
  );
}

export default function HistoryPage({ onRequireLogin }) {
  const { user, loading: checking, request, sessionError, retrySession } = useAuth();
  const [offset, setOffset] = useState(0);
  const [records, setRecords] = useState(null);
  const [error, setError] = useState('');
  const [selected, setSelected] = useState(null);
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    if (!user) return;
    const controller = new AbortController();
    request({
      method: 'get',
      url: '/assessments/',
      params: { offset, limit: pageSize + 1 },
      signal: controller.signal,
    })
      .then(({ data }) => {
        if (!controller.signal.aborted) setRecords(data);
      })
      .catch((err) => {
        if (!controller.signal.aborted) setError(messageFor(err, 'Saved screenings could not be loaded.'));
      });
    return () => controller.abort();
  }, [request, user, offset, attempt]);

  function changePage(nextOffset) {
    setRecords(null);
    setError('');
    setSelected(null);
    setOffset(nextOffset);
  }
  const visible = records?.slice(0, pageSize) || [];
  const points = [...visible]
    .reverse()
    .map((record) => ({
      time: localDate(record.created_at),
      score: Number((record.risk_score * 100).toFixed(1)),
    }));
  return (
    <article className="screen-page history-page">
      <header className="screen-heading">
        <h1>Screening history</h1>
        <p>Revisit screenings you have chosen to save.</p>
      </header>
      {checking ? (
        <p role="status">Checking your session…</p>
      ) : sessionError ? (
        <p role="alert">
          Your session could not be checked.{' '}
          <button className="screen-text" type="button" onClick={retrySession}>
            Retry session
          </button>
        </p>
      ) : !user ? (
        <div className="history-empty">
          <h2>Sign in to view your screenings.</h2>
          <button type="button" onClick={onRequireLogin} className="screen-primary">
            Sign in <ArrowRight size={16} />
          </button>
        </div>
      ) : error ? (
        <p role="alert" className="screen-error">
          {error}{' '}
          <button
            className="screen-text"
            type="button"
            onClick={() => {
              setError('');
              setAttempt(attempt + 1);
            }}
          >
            Retry
          </button>
        </p>
      ) : !records ? (
        <p role="status">Loading saved screenings…</p>
      ) : !visible.length ? (
        <div className="history-empty">
          <h2>No saved screenings yet.</h2>
          <p>After completing a questionnaire, choose Save to history to keep the result here.</p>
          <a className="screen-primary" href="#assessment">
            Start screening <ArrowRight size={16} />
          </a>
        </div>
      ) : (
        <>
          <section className="result-section history-chart">
            <h2>Model scores over time</h2>
            <p>
              Scores for the screenings on this page, from oldest to newest. The table below includes each
              score, model and overall indicator.
            </p>
            <div
              className="trend-visual"
              role="img"
              aria-label={
                'Model scores for ' + points.length + ' screenings. Exact values follow in the table.'
              }
            >
              <ResponsiveContainer width="100%" height={180}>
                <AreaChart data={points} margin={{ top: 8, right: 14, bottom: 0, left: 0 }}>
                  <CartesianGrid vertical={false} stroke="var(--line)" />
                  <XAxis dataKey="time" hide />
                  <YAxis domain={[0, 100]} unit="%" width={49} tick={{ fontSize: 11 }} />
                  <Tooltip formatter={(value) => [value + '%', 'Model score']} />
                  <Area
                    type="linear"
                    dataKey="score"
                    stroke="var(--teal)"
                    fill="var(--accent-soft)"
                    strokeWidth={2}
                    dot={{ r: 3 }}
                    isAnimationActive="auto"
                    animationDuration={550}
                  />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          </section>
          <section className="result-section">
            <h2>Saved screenings</h2>
            <div className="screen-table-wrap">
              <table>
                <caption className="screen-sr">Saved screenings, newest first</caption>
                <thead>
                  <tr>
                    {['Date', 'Model', 'Symptoms', 'Score', 'Indicator', 'Details'].map((name) => (
                      <th key={name} scope="col">
                        {name}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {visible.map((a) => (
                    <tr key={a.id}>
                      <th scope="row">{localDate(a.created_at)}</th>
                      <td>{modelName(a.model_used)}</td>
                      <td>{a.symptom_count}/13</td>
                      <td>{(100 * a.risk_score).toFixed(1)}%</td>
                      <td>{a.risk_indicator}</td>
                      <td>
                        <button
                          type="button"
                          className="screen-text"
                          aria-label={'Details for screening ' + a.id}
                          aria-expanded={selected === a.id}
                          onClick={() => setSelected(selected === a.id ? null : a.id)}
                        >
                          {selected === a.id ? 'Close' : 'View'} <ChevronDown size={14} />
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            {selected !== null && <SavedDetail id={selected} key={selected} />}
            {(offset > 0 || records.length > pageSize) && (
              <div className="screen-actions">
                <button
                  type="button"
                  className="screen-secondary"
                  disabled={offset === 0}
                  onClick={() => changePage(offset - pageSize)}
                >
                  <ChevronLeft size={16} /> Newer
                </button>
                <button
                  type="button"
                  className="screen-secondary"
                  disabled={records.length <= pageSize}
                  onClick={() => changePage(offset + pageSize)}
                >
                  Older <ChevronRight size={16} />
                </button>
              </div>
            )}
          </section>
        </>
      )}
    </article>
  );
}
