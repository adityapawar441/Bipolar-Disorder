import { Check } from 'lucide-react';

export default function ScanAnalysis({ file, activity, onCancel }) {
  const sent = activity.phase === 'analyzing';
  const progress = Math.floor(activity.loaded / file.size * 100);
  return <div className="analysis-readout">
      <h3 role="status">{sent ? 'Analyzing scan' : 'Sending scan'}</h3>
      <p>{sent ? 'Waiting for the model’s score and input grid.' : 'Transferring your file to the imaging model.'}</p>
      <ol className="analysis-stages" aria-label="Analysis steps">
        <li data-state={sent ? 'done' : 'active'} aria-current={sent ? undefined : 'step'}>
          <span className="analysis-node">{sent ? <Check size={12} /> : '1'}</span>Upload
        </li>
        <li data-state={sent ? 'active' : 'waiting'} aria-current={sent ? 'step' : undefined}>
          <span className="analysis-node">2</span>Score
        </li>
        <li data-state="waiting"><span className="analysis-node">3</span>Result</li>
      </ol>
      <div className="analysis-tools">
        <span className="analysis-transfer">{sent ? 'Upload complete' : progress + '% uploaded'}</span>
        <button type="button" onClick={onCancel}>Cancel analysis</button>
      </div>
    </div>;
}
