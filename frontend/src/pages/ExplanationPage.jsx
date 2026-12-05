import { useState } from 'react';
import { ArrowLeft } from 'lucide-react';

const methods = ['SHAP', 'LIME'];

export default function ExplanationPage({ result }) {
  const [method, setMethod] = useState('SHAP');
  const explanation = result.explanation;
  const shap = method === 'SHAP';
  const items = (shap ? explanation?.shap_explanations : explanation?.lime_explanations) || [];
  const available = shap ? explanation?.shap_available : explanation?.lime_available;
  const unit = explanation?.shap_unit === 'log_odds' ? 'log-odds' : 'probability units';
  const magnitude = Math.max(...items.map((item) => Math.abs(shap ? item.shap_value : item.weight)), 0.0001);
  return (
    <article className="screen-page explanation-page">
      <a className="screen-text no-print" href="#result">
        <ArrowLeft size={16} /> Back to result
      </a>
      <header className="screen-heading">
        <h1>What shaped your score?</h1>
        <p>
          {result.model_name} scored this screening at {(100 * result.risk_score).toFixed(1)}%. Explore how
          your answers contributed to the model output.
        </p>
      </header>
      <fieldset className="method-switch no-print">
        <legend className="screen-sr">Explanation method</legend>
        {methods.map((name) => (
          <label className={'screen-choice' + (method === name ? ' chosen' : '')} key={name}>
            <input type="radio" name="method" checked={method === name} onChange={() => setMethod(name)} />
            {name}
          </label>
        ))}
      </fieldset>
      <section className="result-section">
        <h2>{shap ? 'Feature contributions' : 'Local decision rules'}</h2>
        <p>
          {shap
            ? 'SHAP shows how each response moved the model output relative to its baseline. Contributions are measured in ' +
              unit +
              '.'
            : 'LIME approximates the model near this set of answers. A positive rule weight pushes that approximation toward the positive class.'}
        </p>
        {!available || !items.length ? (
          <p className="screen-notice" role="status">
            {method} was unavailable for this result.
          </p>
        ) : (
          <ol className="contribution-list" key={method}>
            {items.map((item) => {
              const value = shap ? item.shap_value : item.weight;
              return (
                <li key={shap ? item.feature : item.rule}>
                  <div>
                    <strong>{item.display_name}</strong>
                    <span>{shap ? 'Answer value: ' + item.user_value : item.rule}</span>
                  </div>
                  <span className="contribution-track" aria-hidden="true">
                    <i
                      style={{ width: (Math.abs(value) / magnitude) * 100 + '%' }}
                      className={value < 0 ? 'down' : ''}
                    />
                  </span>
                  <output aria-label={shap ? 'SHAP contribution' : 'LIME rule weight'}>
                    {value > 0 ? '+' : ''}
                    {value.toFixed(3)}
                  </output>
                </li>
              );
            })}
          </ol>
        )}
      </section>
      <a className="screen-secondary no-print" href="#history">
        View saved history
      </a>
    </article>
  );
}
