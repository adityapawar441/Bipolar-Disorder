import { useState } from 'react';
import { ArrowRight, ArrowUpRight, Brain, ChartNoAxesColumn, ScanLine } from 'lucide-react';
import api, { messageFor } from '../api/client';

export default function DashboardPage() {
  const [metrics, setMetrics] = useState(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);

  async function loadBenchmarks() {
    if (metrics || loading) return;
    setLoading(true);
    setError('');
    try {
      const { data } = await api.get('/ml/models');
      setMetrics(data);
    } catch (err) {
      setError(messageFor(err, 'The benchmark could not be loaded.'));
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="home-page">
      <section className="home-hero">
        <div className="home-hero-copy">
          <h1>
            <span className="headline-line">A clearer view</span>{' '}
            <span className="headline-line">of your mood.</span>
          </h1>
          <p className="home-intro">
            Reflect on changes in your mood, sleep and energy with a guided screening, then explore what
            shaped your result.
          </p>
          <div className="home-actions">
            <a href="#assessment" className="home-primary">
              Start screening <ArrowRight size={17} aria-hidden="true" />
            </a>
            <a href="#history" className="home-secondary">
              View history <ArrowUpRight size={15} aria-hidden="true" />
            </a>
          </div>
          <p className="home-meta">Answer 16 questions without an account.</p>
        </div>
        <figure className="home-hero-art">
          <div className="home-film">
            <img
              src="/images/mindscreen-cover.webp"
              alt="Axial T1 brain image from the research collection"
              width="1060"
              height="800"
              fetchPriority="high"
            />
          </div>
          <figcaption>Reference scan from the <a href="#imaging">brain imaging workspace</a>.</figcaption>
        </figure>
      </section>

      <section className="home-section" aria-labelledby="explore-heading">
        <div className="home-section-title">
          <h2 id="explore-heading">Explore MindScreen</h2>
          <p>Tools for personal screening and research.</p>
        </div>
        <div className="home-options">
          <a className="home-option" href="#assessment">
            <span className="home-option-icon">
              <Brain aria-hidden="true" />
            </span>
            <div>
              <h3>Mood screening</h3>
              <p>Answer the questionnaire and explore how the model scored your responses.</p>
            </div>
            <ArrowUpRight aria-hidden="true" />
          </a>
          <a className="home-option" href="#imaging">
            <span className="home-option-icon">
              <ScanLine aria-hidden="true" />
            </span>
            <div>
              <h3>Brain imaging</h3>
              <p>Explore the separate brain MRI research workflow.</p>
            </div>
            <ArrowUpRight aria-hidden="true" />
          </a>
        </div>
        <details
          className="home-benchmarks"
          onToggle={(event) => {
            if (event.currentTarget.open) loadBenchmarks();
          }}
        >
          <summary>
            <ChartNoAxesColumn size={20} aria-hidden="true" /> Compare screening models
          </summary>
          {loading && <p role="status">Loading benchmark results…</p>}
          {error && (
            <p role="alert">
              {error}{' '}
              <button type="button" onClick={loadBenchmarks}>
                Try again
              </button>
            </p>
          )}
          {metrics && (
            <>
              <p>
                {metrics.dataset_source === 'custom' ? 'Custom dataset' : 'Synthetic questionnaire data'} ·{' '}
                {metrics.train_size} training records · {metrics.test_size} test records. These figures
                measure performance on this dataset.
              </p>
              <div className="screen-table-wrap">
                <table>
                  <caption className="screen-sr">Held-out model benchmark</caption>
                  <thead>
                    <tr>
                      {['Classifier', 'Accuracy', 'Precision', 'Recall', 'F1', 'ROC AUC'].map((label) => (
                        <th scope="col" key={label}>
                          {label}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {Object.values(metrics.models || {}).map((m) => (
                      <tr key={m.id}>
                        <th scope="row">{m.name}</th>
                        {['accuracy', 'precision', 'recall', 'f1', 'roc_auc'].map((field) => (
                          <td key={field}>{Number(m[field]).toFixed(3)}</td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </details>
      </section>
      <footer className="home-footer">
        MindScreen is a research screening tool. A licensed clinician can interpret your symptoms in context.
      </footer>
    </div>
  );
}
