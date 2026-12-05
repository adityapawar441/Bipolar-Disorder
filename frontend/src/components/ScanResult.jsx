import { useEffect, useLayoutEffect, useRef, useState, useSyncExternalStore } from 'react';
import { Layers, RotateCcw } from 'lucide-react';
import ScanAnalysis from './ScanAnalysis';
import './scan-result-motion.css';

const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
function onMotionChange(listener) {
  reducedMotion.addEventListener('change', listener);
  return () => reducedMotion.removeEventListener('change', listener);
}
const prefersReducedMotion = () => reducedMotion.matches;

function ScoreChart({ result }) {
  const score = result.model_score;
  const cutoff = result.decision_threshold;
  const group = result.predicted_group === 'bipolar' ? 'Bipolar study group' : 'Control study group';
  const relation = score === cutoff ? 'at' : score > cutoff ? 'above' : 'below';
  const precision = score !== cutoff && score.toFixed(3) === cutoff.toFixed(3) ? 6 : 3;
  return <figure className="scan-score-chart" aria-labelledby="score-caption">
    <figcaption id="score-caption">How the model assigned this scan</figcaption>
    <p className="scan-assignment"><span>{group}</span></p>
    <p>The scan score is {relation} the cutoff. Scores at or above it receive the bipolar study group assignment.</p>
    <dl className="scan-values">
      <div><dt><i className="score-key" aria-hidden="true" />Scan score</dt><dd>{score.toFixed(precision)}</dd></div>
      <div><dt><i className="cutoff-key" aria-hidden="true" />Decision cutoff</dt><dd>{cutoff.toFixed(precision)}</dd></div>
    </dl>
    <div className="scan-scale" aria-hidden="true"
      style={{ '--scan-score': score * 100 + '%', '--decision-cutoff': cutoff * 100 + '%',
        '--score-gap': Math.abs(score - cutoff) * 100 + '%', '--trace-origin': score < cutoff ? 'right' : 'left' }}>
      <span className="scan-bipolar-range" /><span className="scan-gap-trace" />
      <i className="scan-cutoff" /><i className="scan-score-marker" />
    </div>
    <div className="scan-axis" aria-hidden="true"><span>0</span><span>0.5</span><span>1</span></div>
  </figure>;
}

function ModelInput({ grid }) {
  const ref = useRef(null);
  useLayoutEffect(() => {
    const canvas = ref.current;
    const context = canvas.getContext('2d');
    const image = context.createImageData(canvas.width, canvas.height);
    grid.pixels.forEach((row, y) => row.forEach((value, x) => {
      const offset = 4 * (y * canvas.width + x);
      image.data.set([value, value, value, 255], offset);
    }));
    context.putImageData(image, 0, 0);
  }, [grid]);
  return <canvas ref={ref} width={grid.pixels[0].length} height={grid.pixels.length}
    role="img" aria-label="Model input" aria-describedby="scan-grid-description" />;
}

function UploadedSlice({ file, onDecode }) {
  const image = useRef(null);
  useEffect(() => {
    let active = true;
    const url = URL.createObjectURL(file);
    image.current.src = url;
    image.current.decode().then(
      () => { if (active) onDecode('ready'); },
      () => { if (active) onDecode('unavailable'); },
    );
    return () => { active = false; URL.revokeObjectURL(url); };
  }, [file, onDecode]);
  return <img className="scan-stage__source" ref={image} alt="Uploaded slice" />;
}

function CohortChart({ result, external, grmpy, format }) {
  const key = format === 'jpeg' ? 'jpeg85' : result.modality === 'volume' ? 'volume' : 'png';
  const comparison = external?.[result.operating_point]?.[key];
  const penn = grmpy?.[result.operating_point]?.[key];
  const benchmark = result.benchmark;
  const stats = comparison || (format === 'jpeg' && benchmark.jpeg_quality_85) || benchmark;
  const actualBipolar = comparison ? external.cohort.bipolar : benchmark.test_bipolar;
  const acceptedControls = stats.confusion.fp + stats.confusion.tn;
  const rows = [
    ['Bipolar cases identified', stats.confusion.tp, actualBipolar],
    ['Accepted controls flagged', stats.confusion.fp, acceptedControls],
  ];
  const source = comparison ? 'Independent study (TCP)' : 'Original study holdout';
  const total = comparison ? stats.total : benchmark.test_subjects;
  return <figure className="scan-cohort" aria-labelledby="cohort-caption">
    <figcaption id="cohort-caption">How this mode performed</figcaption>
    <p className="scan-caption">{source} · {total} participants{format === 'jpeg' && ' · JPEG quality 85'}</p>
    <dl>{rows.map(([label, count, totalCount]) => <div key={label}>
      <dt>{label}</dt><dd>{count} of {totalCount}</dd>
      <div className="cohort-track" aria-hidden="true"><span style={{ width: (totalCount ? count / totalCount * 100 : 0) + '%' }} /></div>
    </div>)}</dl>
    {comparison?.rejected > 0 && <p className="scan-caption">{comparison.rejected} of the {total} participants had no usable result.</p>}
    {penn && <p className="scan-caption">In the Pennsylvania study, this mode identified <strong>{penn.confusion.tp} of {grmpy.cohort.bipolar}</strong> bipolar-spectrum cases and correctly classified {penn.confusion.tn} of {grmpy.cohort.control} controls.</p>}
  </figure>;
}

export default function ScanResult({ result, file, activity, external, grmpy, modeLabel, onCancel }) {
  const heading = useRef(null);
  const [sourceStatus, setSourceStatus] = useState('loading');
  const [sweepDone, setSweepDone] = useState(false);
  const [gridDone, setGridDone] = useState(false);
  const [run, setRun] = useState(0);
  const reduce = useSyncExternalStore(onMotionChange, prefersReducedMotion);
  const isRaster = result ? result.modality === 'image' : /\.(jpe?g|png)$/i.test(file.name);
  const hasSource = isRaster && sourceStatus !== 'unavailable';
  const grid = result?.input_grid;
  let phase = 'scan';
  if (result) {
    if (reduce || !grid || gridDone) phase = 'score';
    else if (!hasSource || sweepDone) phase = 'grid';
  }
  useEffect(() => {
    const title = heading.current;
    title.focus({ preventScroll: true });
    title.scrollIntoView({ block: 'start' });
  }, []);
  const format = result?.input_format || (isRaster ? (/\.jpe?g$/i.test(file.name) ? 'jpeg' : 'png') : 'nifti');
  function replay() {
    setSweepDone(false);
    setGridDone(false);
    setRun(value => value + 1);
  }
  return <section className="imaging-result" data-phase={phase} aria-labelledby="image-result">
    <header className="scan-result-heading">
      <div>
        <h2 ref={heading} id="image-result" tabIndex={-1} aria-live="polite">{result ? 'Research result' : 'Scan analysis'}</h2>
        <p>{file.name} · {modeLabel}</p>
      </div>
      {!reduce && <button className="walkthrough-replay" type="button" onClick={replay}
        disabled={!grid} style={grid ? undefined : { visibility: 'hidden' }}>
        <RotateCcw size={15} aria-hidden="true" />Replay walkthrough
      </button>}
    </header>
    <section className="scan-input-panel" aria-labelledby="scan-input-heading">
      <h3 id="scan-input-heading">From scan to score</h3>
      <div className="scan-scene-layout">
        <figure className="scan-stage" data-image-ready={sourceStatus === 'ready'} data-has-source={hasSource}>
          <div className="scan-stage__screen">
            {hasSource ? <UploadedSlice file={file} onDecode={setSourceStatus} /> : !grid &&
              <span className="scan-stage__placeholder"><Layers aria-hidden="true" />{isRaster ? 'Preview unavailable' : 'T1 volume'}</span>}
            {grid && <div key={run} className="scan-stage__grid" onAnimationEnd={event => {
              if (event.target === event.currentTarget && event.animationName === 'walkthrough-grid-reveal') setGridDone(true);
            }}><ModelInput grid={grid} /></div>}
            {hasSource && <i key={'line-' + run} className="scan-stage__line" aria-hidden="true" onAnimationEnd={event => {
              if (event.animationName === 'walkthrough-source-scan') setSweepDone(true);
            }} />}
          </div>
          <figcaption>
            <span className="scan-stage__caption-normal">{phase === 'scan' ? (hasSource ? 'Uploaded slice' : 'Uploaded file')
              : phase === 'grid' ? 'Revealing the model grid' : 'Model input grid'}</span>
            <span className="scan-stage__caption-static">{hasSource && grid ? 'Uploaded slice and model grid' : grid ? 'Model input grid' : 'Uploaded file'}</span>
          </figcaption>
          {result && <p id="scan-grid-description">{grid?.description || result.benchmark.input_representation}</p>}
        </figure>
        {result ? <div className="scan-readout"><ScoreChart result={result} /></div>
          : <ScanAnalysis file={file} activity={activity} onCancel={onCancel} />}
      </div>
    </section>
    {result && <>
      <CohortChart result={result} external={external} grmpy={grmpy} format={format} />
      <p className="scan-limitation">{result.limitation}</p>
    </>}
  </section>;
}
