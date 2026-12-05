import { useEffect, useRef, useState } from 'react';
import { FileImage, ScanLine, Upload } from 'lucide-react';
import api, { messageFor } from '../api/client';
import ScanResult from '../components/ScanResult';
import './imaging-motion.css';

const percent = (value) => new Intl.NumberFormat(undefined, {
  style: 'percent', maximumFractionDigits: 1,
}).format(value);

const modes = { high_sensitivity: 'Higher sensitivity', standard: 'Standard comparison' };

function ModeComparison({ file, benchmarks }) {
  if (!benchmarks?.volume?.standard_operating_point) return null;
  if (!file) return <p className="file-hint">Standard comparison is selected by default. Choose a file to compare the original study’s detection rates and false positives for that format.</p>;
  const jpeg = /\.jpe?g$/i.test(file.name);
  const slice = jpeg || /\.png$/i.test(file.name);
  const high = slice ? benchmarks.image : benchmarks.volume;
  const standard = high.standard_operating_point;
  const format = jpeg ? 'quality-85 JPEG' : slice ? 'PNG' : 'whole-volume NIfTI';
  const points = [
    ['Standard comparison', jpeg ? standard.jpeg_quality_85 : standard],
    ['Higher sensitivity', jpeg ? high.jpeg_quality_85 : high],
  ];
  return <div className="model-notes">
    <p>Original study: held-out {format} results for the two operating points</p>
    <ul>{points.map(([label, metrics]) => metrics && <li key={label}><strong>{label}.</strong> Identified {metrics.confusion.tp}/{high.test_bipolar} bipolar-group participants. False positives affected {metrics.confusion.fp}/{high.test_control} controls. Overall accuracy was {percent(metrics.accuracy)}.</li>)}</ul>
  </div>;
}

function ExternalBenchmark({ report, grmpy = false }) {
  const headingId = grmpy ? 'grmpy-results' : 'external-results';
  const heading = grmpy ? 'Pennsylvania cohort' : 'Independent cohort';
  const groups = Object.entries({ standard: 'Standard', high_sensitivity: 'Higher sensitivity' }).filter(([key]) => report[key]);
  const rows = groups.flatMap(([key, label]) => {
    const { png, jpeg85, volume } = report[key];
    const same = ['tp', 'tn', 'fp', 'fn'].every((field) => png.confusion[field] === jpeg85.confusion[field])
      && png.total === jpeg85.total && png.accepted === jpeg85.accepted && report[key].jpeg85_changes_from_png === 0;
    const formats = same ? [['PNG / JPEG', png]] : [['PNG', png], ['JPEG', jpeg85]];
    return [...formats, ['Volume', volume]].map(([format, result]) => ({ label, format, result }));
  });
  return <section aria-labelledby={headingId}>
    <h2 id={headingId}>{heading}</h2>
    <p>{report.cohort.bipolar} {grmpy ? 'adults with a bipolar-spectrum diagnosis' : 'participants with bipolar I'} and {report.cohort.control} controls came from <a href={report.source}>{report.study}, release {report.release}</a>. The model and cutoffs were fixed before scoring.</p>
    <div className="screen-table-wrap" role="region" tabIndex={0} aria-label={heading + ' results'}><table>
      <thead><tr><th scope="col">Mode and input</th><th scope="col">Correct</th><th scope="col">Bipolar group identified</th><th scope="col">False positives among accepted controls</th></tr></thead>
      <tbody>{rows.map(({ label, format, result }) => <tr key={label + format}>
        <th scope="row">{label}, {format}</th>
        <td>{result.confusion.tp + result.confusion.tn}/{result.total} ({percent(result.accuracy)})</td>
        <td>{result.confusion.tp}/{report.cohort.bipolar}</td>
        <td>{result.confusion.fp}/{result.confusion.fp + result.confusion.tn}</td>
      </tr>)}</tbody>
    </table></div>
    <p className="model-notes">Accuracy includes all {report.standard.volume.total} selected participants. {report.standard.volume.rejected > 0 && <>For Standard volumes, {report.missing_volume} scans were unavailable and {report.standard.volume.api_rejected} failed the input check. </>}JPEGs used quality 85.</p>
  </section>;
}

function Benchmark({ numbers, modality }) {
  const standard = numbers.standard_operating_point;
  const targets = numbers.selection_targets;
  const rows = [
    ['Correct classifications', numbers.correct + ' of ' + numbers.test_subjects],
    ['Accuracy', percent(numbers.accuracy)],
    ['Always choosing control', percent(numbers.baseline_accuracy)],
    ['Balanced accuracy', percent(numbers.balanced_accuracy)],
    ['Bipolar group identified', numbers.confusion.tp + ' of ' + numbers.test_bipolar],
    ['Bipolar group missed', numbers.confusion.fn + ' of ' + numbers.test_bipolar],
    ['Controls assigned to the bipolar group', numbers.confusion.fp + ' of ' + numbers.test_control],
  ];
  const isSlice = modality === 'image';
  const evalRows = [
    ['Higher sensitivity, training-fold predictions', numbers.development_oof],
    ['Higher sensitivity, nested validation', numbers.nested_validation],
    ['Standard comparison, nested validation', standard?.nested_validation],
    ['Higher sensitivity, held-out ' + (isSlice ? 'PNGs' : 'volumes'), numbers],
    ['Higher sensitivity, held-out JPEGs (quality 85)', numbers.jpeg_quality_85],
    ['Standard comparison, held-out ' + (isSlice ? 'PNGs' : 'volumes'), standard],
    ['Standard comparison, held-out JPEGs (quality 85)', standard?.jpeg_quality_85],
    ['Earlier deployed model, held-out', numbers.previous_model],
    ['Earlier deployed model, nested validation', numbers.previous_model?.nested_validation],
    ['First revised candidate, held-out', numbers.first_locked_trial],
    ['Fixed logistic baseline, held-out at 0.50', numbers.model_baseline],
  ];
  return <>
    <p><strong>Higher sensitivity.</strong> {numbers.input_representation}. {Number.isFinite(numbers.decision_threshold) && <>Score cutoff {numbers.decision_threshold.toFixed(3)}.</>}</p>
    <dl className="imaging-metrics">{rows.map(([label, value]) =>
      <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}</dl>
    {standard && <p><strong>Standard comparison (default).</strong> {standard.input_representation || standard.name} at cutoff {standard.decision_threshold.toFixed(2)}. It identified {standard.confusion.tp} of {numbers.test_bipolar} bipolar-group participants, missed {standard.confusion.fn}, and assigned {standard.confusion.fp} of {numbers.test_control} controls to the bipolar group. Overall accuracy was {percent(standard.accuracy)}.</p>}
    {targets && <>
      <h3>Model selection</h3>
      <p>The training objective prioritised {percent(targets.sensitivity)} sensitivity, with {percent(targets.specificity)} specificity as a secondary goal. On the reused {numbers.test_subjects}-person holdout, measured sensitivity was {percent(numbers.sensitivity)} and specificity was {percent(numbers.specificity)}.</p>
      {numbers.selection_rule && <p className="model-notes">{numbers.selection_rule}</p>}
      <div className="screen-table-wrap" role="region" aria-label="Imaging comparisons" tabIndex={0}><table>
        <caption>Model comparisons and validation results</caption>
        <thead><tr>{['Evaluation', 'Accuracy', 'Sensitivity', 'Specificity', 'Missed bipolar', 'False positives'].map((name) => <th scope="col" key={name}>{name}</th>)}</tr></thead>
        <tbody>{evalRows.map(([label, metrics]) => metrics && <tr key={label}><th scope="row">{label}</th><td>{percent(metrics.accuracy)}</td><td>{percent(metrics.sensitivity)}</td><td>{percent(metrics.specificity)}</td><td>{metrics.confusion.fn}</td><td>{metrics.confusion.fp}</td></tr>)}</tbody>
      </table></div>
    </>}
  </>;
}

export default function ImagingPage() {
  const [file, setFile] = useState(null);
  const [mode, setMode] = useState('standard');
  const [result, setResult] = useState(null);
  const [analysisId, setAnalysisId] = useState(0);
  const [error, setError] = useState('');
  const [activity, setActivity] = useState(null);
  const pending = activity !== null;
  const analyzing = pending && activity.phase !== 'example';
  const [dragging, setDragging] = useState(false);
  const [report, setReport] = useState(null);
  const benchmarks = report?.modalities;
  const external = report?.external_validation;
  const [benchError, setBenchError] = useState('');
  const [retry, setRetry] = useState(0);
  const request = useRef(null);
  const input = useRef(null);
  const analyzeButton = useRef(null);

  useEffect(() => {
    const abort = new AbortController();
    api.get('/imaging/benchmark', { signal: abort.signal }).then(({ data }) => {
      if (!abort.signal.aborted) { setReport(data); setBenchError(''); }
    }).catch((err) => { if (!abort.signal.aborted) setBenchError(messageFor(err, 'Benchmark unavailable.')); });
    return () => abort.abort();
  }, [retry]);
  useEffect(() => () => request.current?.abort(), []);

  function stopRequest() {
    request.current?.abort();
    request.current = null;
    setActivity(null);
  }

  function chooseMode(next) {
    if (mode === next) return;
    stopRequest();
    setMode(next);
    setError('');
    setResult(null);
  }

  function select(chosen) {
    stopRequest();
    setResult(null); setError(''); setFile(null);
    if (!chosen) return;
    const raster = /\.(jpe?g|png)$/i.test(chosen.name);
    if (!raster && !/\.nii(\.gz)?$/i.test(chosen.name)) {
      setError('Choose a single PNG, JPEG or NIfTI (.nii or .nii.gz) file.'); return;
    }
    const limit = raster ? 8 : 64;
    if (!chosen.size || chosen.size > limit * 1024 * 1024) {
      setError(`Choose a nonempty file smaller than or equal to ${limit} MiB.`); return;
    }
    setFile(chosen);
  }

  async function example() {
    select(null);
    if (input.current) input.current.value = '';
    const abort = new AbortController();
    request.current = abort;
    setActivity({ phase: 'example' });
    try {
      const response = await fetch(import.meta.env.BASE_URL + 'images/example-t1.png', { signal: abort.signal });
      if (!response.ok) throw new Error('Example unavailable.');
      const blob = await response.blob();
      if (!abort.signal.aborted) select(new File([blob], 'example-t1.png', { type: 'image/png' }));
    } catch {
      if (!abort.signal.aborted) setError('The example could not be opened. Choose a local file or try again.');
    } finally {
      if (request.current === abort) { request.current = null; setActivity(null); }
    }
  }

  async function analyze(event) {
    event.preventDefault();
    if (!file || request.current) return;
    const abort = new AbortController();
    request.current = abort;
    setAnalysisId(id => id + 1);
    setResult(null); setError(''); setActivity({ phase: 'uploading', loaded: 0 });
    try {
      const { data } = await api.post('/imaging/predict', file, {
        params: { operating_point: mode },
        headers: { 'Content-Type': 'application/octet-stream' }, signal: abort.signal,
        onUploadProgress: ({ loaded }) => {
          if (request.current !== abort || abort.signal.aborted) return;
          const bytes = Math.min(loaded, file.size);
          setActivity({ phase: bytes === file.size ? 'analyzing' : 'uploading', loaded: bytes });
        },
      });
      if (!abort.signal.aborted) setResult(data);
    } catch (err) {
      if (!abort.signal.aborted) setError(messageFor(err, 'The scan could not be processed. Choose another file or try again.'));
    } finally {
      if (request.current === abort) { request.current = null; setActivity(null); }
    }
  }

  return <section className="imaging-page">
    <div className="imaging-heading"><h1>Brain imaging</h1>
      <p>Compare a structural T1 brain MRI with two research groups. This tool cannot diagnose bipolar disorder.</p>
      {external ? <p><strong>Independent test.</strong> Standard whole-volume accuracy was {percent(benchmarks.volume.standard_operating_point.accuracy)} on the original holdout and {percent(external.standard.volume.accuracy)} among {external.standard.volume.total} participants in the Transdiagnostic Connectome Project.</p> : report && <p>Independent-cohort results are unavailable for this model. The original study’s figures describe its own participants.</p>}
    </div>
    <div className="imaging-workspace">
      <div className="imaging-upload">
        <h2>Choose a scan</h2>
        <p>Use a grayscale central axial slice or a whole T1 volume. Files are processed in memory and excluded from account history.</p>
        <form onSubmit={analyze}>
          <div className={'imaging-drop' + (dragging ? ' dragging' : '')}
            onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
            onDragLeave={() => setDragging(false)}
            onDrop={(e) => { e.preventDefault(); setDragging(false); if (input.current) input.current.value = ''; select(e.dataTransfer.files[0]); }}>
            <Upload size={24} aria-hidden="true" />
            <label htmlFor="mri-file">Choose or drop one file</label>
            <input id="mri-file" ref={input} type="file" accept=".jpg,.jpeg,.png,.nii,.nii.gz" aria-describedby="mri-types" onChange={(e) => select(e.target.files[0])} />
            <p className="file-hint" id="mri-types">PNG or JPEG up to 8 MiB. NIfTI (.nii or .nii.gz) up to 64 MiB.</p>
          </div>
          {file && <p key={file.name + file.lastModified} className="file-choice" role="status"><FileImage size={17} aria-hidden="true" />{file.name}</p>}
          <fieldset className="method-switch imaging-actions">
            <legend>Operating point</legend>
            {['standard', 'high_sensitivity'].map((key) =>
              <label key={key} className={'screen-choice' + (key === mode ? ' chosen' : '')}>
                <input type="radio" name="operating-point" checked={key === mode} onChange={() => chooseMode(key)} />{modes[key]}
              </label>)}
          </fieldset>
          <ModeComparison file={file} benchmarks={benchmarks} />
          {error && <p className="imaging-error" role="alert">{error}</p>}
          <div className="imaging-actions"><button className="button analyze-trigger" ref={analyzeButton} type="submit" disabled={!file || pending}><ScanLine size={18} aria-hidden="true" />{analyzing ? 'Analysis in progress' : 'Analyze scan'}</button>
          <button type="button" className="button secondary" onClick={example} disabled={pending}>Use example image</button></div>
          {activity?.phase === 'example' && <p role="status" className="file-hint">Opening the example image…</p>}
        </form>
        {file && (analyzing || result) && <ScanResult key={analysisId} file={file} result={result} activity={activity}
          external={external} grmpy={report?.grmpy_validation} modeLabel={modes[result?.operating_point || mode]}
          onCancel={() => { stopRequest(); requestAnimationFrame(() => analyzeButton.current?.focus()); }} />}
      </div>
      <aside className="imaging-aside">{external && <ExternalBenchmark report={external} />}
        {report?.grmpy_validation && <ExternalBenchmark report={report.grmpy_validation} grmpy />}
        <h2>Original-study benchmark</h2>
        <p>Each participant belongs to one split. Compare how many bipolar-group participants each mode identified and how many controls it assigned to that group.</p>
        {benchError ? <p role="alert">{benchError} <button type="button" onClick={() => setRetry(value => value + 1)}>Retry</button></p> :
        !benchmarks ? <p role="status">Loading benchmark…</p> :
        Object.entries(benchmarks).map(([key, numbers]) => <details key={key}><summary>{key === 'image' ? 'Single slice (PNG or JPEG)' : 'Whole volume (NIfTI)'}</summary>
          <Benchmark numbers={numbers} modality={key} /><p className="model-notes">{numbers.train_subjects} participants were used for training and model selection. The fixed comparison used {numbers.model_baseline.name} at a score cutoff of 0.50.</p></details>)}
      </aside>
    </div>
  </section>;
}
