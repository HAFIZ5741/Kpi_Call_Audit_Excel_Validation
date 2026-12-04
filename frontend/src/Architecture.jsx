import { useState } from 'react'
import './Architecture.css'

const pipeline = [
  {
    title: 'Upload and queue', handoff: 'Audio file → queued audit',
    steps: [
      ['Receive the recording', 'The Overview page sends the file bytes to POST /api/audits with the filename. FastAPI accepts WAV, MP3, M4A, FLAC, and OGG files up to 100 MB and rejects empty uploads.'],
      ['Create a job', 'FastAPI gives the recording a unique ID and stores the source audio and job.json under output/dashboard/<job-id>/. It returns the queued job immediately. A background worker processes one recording at a time.'],
    ],
  },
  {
    title: 'Prepare audio', handoff: 'Original recording → standardized WAV',
    steps: [
      ['Convert with FFmpeg', 'The worker decodes the upload and converts it to 16 kHz, mono, 16-bit PCM audio. This gives the speech services a consistent sample format and time base.'],
      ['Hand off the WAV', 'The converted file goes into the job’s audio folder. The speaker-wise transcriber checks the file before submitting it for diarization.'],
    ],
  },
  {
    title: 'Separate speakers and transcribe', handoff: 'WAV → timestamped speaker turns with text',
    steps: [
      ['Identify who spoke when', 'Pyannote returns a list of speaker turns. Each turn already has a speaker ID, start time, and end time. For example, Speaker A may occupy 00:00–00:04.8.'],
      ['Cut and transcribe each turn', 'The worker cuts the audio using that turn’s start and end times, adds a small amount of boundary padding, and sends only that clip to Bodhan. Bodhan returns the words spoken in the clip. It does not need to return timestamps.'],
      ['Align text with timestamps', 'The worker already knows which diarization turn produced each clip. It copies the returned text onto that same turn, preserving its speaker ID, start time, end time, and overlap information.'],
      ['Handle incomplete speech', 'JSON and text transcripts are written to the transcript folder. A failed or missing transcript stops the audit. A partial transcript can continue and flags the completed audit for review.'],
    ],
  },
  {
    title: 'Classify speaker roles', handoff: 'Speaker IDs → business roles',
    steps: [
      ['Interpret the conversation', 'The role classifier sends the speaker-wise conversation to the Qwen LLM. It uses dialogue context to assign each speaker a role: relationship manager (RM), customer, or unknown.'],
      ['Attach roles to turns', 'The classifier validates the assignments and adds roles to the transcript segments. It saves JSON and text in the roles folder. If model classification fails, the fallback flags the recording for manual review.'],
    ],
  },
  {
    title: 'Validate KPIs', handoff: 'Role-enriched transcript → evidence and verdicts',
    steps: [
      ['Evaluate the full conversation', 'The validator checks transcript quality and builds a prompt for brokerage reduction, unauthorized access, unauthorized trading, and financial misconduct. It checks the model’s context budget before requesting verdicts.'],
      ['Verify the evidence', 'The parser checks model citations against the transcript. A confirmed violation with no verified supporting quote is downgraded to insufficient evidence. The quality gate also evaluates whether a person needs to review the result.'],
      ['Save the audit result', 'The validation JSON contains the KPI verdicts, supporting evidence, review reasons, and processing metadata. A failed inference or exceeded context budget stops the dashboard job before Excel generation.'],
    ],
  },
  {
    title: 'Generate the Excel report', handoff: 'Validated findings → downloadable workbook',
    steps: [
      ['Build the workbook', 'The Excel reporter reads the validation result and writes report.xlsx in the job folder. Its Call_Audit_Report worksheet records confirmed violations and includes findings pending review by default.'],
      ['Deliver the result', 'The worker marks the job complete. Open the recording for its KPI verdicts, or use Reports to download the workbook through GET /api/audits/<job-id>/report.'],
    ],
  },
]

const journey = [
  ['Upload', 'Start with a recorded call', 'Choose the call you want to audit. It joins the queue.'],
  ['Prepare audio', 'Get the sound ready', 'Different recording formats are converted into one format the speech tools can read.'],
  ['Separate & write', 'Match text to the right speaker and time', 'Diarization supplies the speaker and time. STT supplies only the words. The system joins them because STT receives one diarized audio clip at a time.'],
  ['Identify roles', 'See who said what', 'The system uses the conversation to identify the relationship manager and customer. Unclear roles can go to review.'],
  ['Check the call', 'Connect a finding to the words spoken', 'The audit checks brokerage reduction, unauthorized access, unauthorized trading, and financial misconduct. Here is one example finding.'],
  ['Excel report', 'Give the reviewer the evidence', 'Confirmed violations go into Excel with the speaker, time, and quote.'],
]
const quote = 'Please read me the one-time password you just received.'

function SoundBars() {
  return <div className="sound-bars" aria-hidden="true">{[18,32,20,48,62,36,22,52,76,42,24,58,38,16,34,54,70,44,22,12].map((height,i)=><i key={i} style={{height}} />)}</div>
}

function AlignmentExample() {
  return <div className="alignment-demo">
    <div className="align-row">
      <div className="align-label"><b>1</b><span>Diarization</span><small>who + when</small></div>
      <div className="speaker-timeline" aria-label="Diarization identifies speaker A from 00:00 to 00:04.8 and speaker B from 00:04.8 to 00:09.2">
        <span className="speaker-a">Speaker A<small>00:00–00:04.8</small></span>
        <span className="speaker-b">Speaker B<small>00:04.8–00:09.2</small></span>
      </div>
    </div>
    <div className="align-arrow">↓ Cut one audio clip for each time block</div>
    <div className="align-row">
      <div className="align-label"><b>2</b><span>Speech-to-text</span><small>words only</small></div>
      <div className="stt-clips">
        <span><small>Clip A → STT</small>“Please read the OTP.”<em>No timestamp returned</em></span>
        <span><small>Clip B → STT</small>“I just received it.”<em>No timestamp returned</em></span>
      </div>
    </div>
    <div className="align-arrow">↓ Put each text result back on its source block</div>
    <div className="align-row result-row">
      <div className="align-label"><b>3</b><span>Aligned result</span><small>who + when + words</small></div>
      <div className="aligned-lines">
        <span><b>Speaker A · 00:00–00:04.8</b>“Please read the OTP.”</span>
        <span><b>Speaker B · 00:04.8–00:09.2</b>“I just received it.”</span>
      </div>
    </div>
    <div className="plain-rule"><strong>The simple rule</strong><span>STT text</span><b>+</b><span>diarization speaker and time</span><b>=</b><span>timestamped transcript</span></div>
  </div>
}

function Example({ step }) {
  if (step === 0) return <div className="audio-card"><SoundBars/><strong>Customer call.mp3</strong><small>Recording received · In queue</small></div>
  if (step === 1) return <div className="conversion"><div>Original recording<strong>MP3</strong></div><b aria-hidden="true">→</b><div>Ready for speech tools<strong>WAV</strong></div></div>
  if (step === 2) return <AlignmentExample/>
  if (step === 3) return <div className="chat-preview">
    <div><small>00:00–00:04.8 · Relationship manager</small><q>{quote}</q></div>
    <div><small>00:04.8–00:09.2 · Customer</small><q>I just got the message.</q></div>
  </div>
  if (step === 4) return <div className="evidence-preview"><small>00:00–00:04.8 · Relationship manager</small><blockquote>“{quote}”</blockquote><strong>⚑ Unauthorized access</strong><p>Asking a customer to share a one-time password breaks the call policy.</p></div>
  return <div className="sheet-preview"><strong>▦ &nbsp; Call_Audit_Report</strong><div><table><caption>Example Excel row · selected columns</caption><thead><tr>{['Violated KPI','Speaker','Evidence Timestamp','Evidence Quote'].map(label=><th key={label}>{label}</th>)}</tr></thead><tbody><tr><td>Unauthorized Access</td><td>RM</td><td>00:00–00:04.8</td><td>{quote}</td></tr></tbody></table></div></div>
}

export default function Architecture() {
  const [step, setStep] = useState(0)
  return <article className="architecture">
    <h1>From call to audit report</h1>
    <p>Follow a fictional customer call. Select a step to see what happens to it.</p>
    <div className="journey-map" aria-label="Walkthrough steps">{journey.map(([label],i)=><button key={label} aria-current={i===step?'step':undefined} onClick={()=>setStep(i)}><span>{i+1}</span>{label}</button>)}</div>
    <section className="walkthrough" aria-label="Example call walkthrough">
      <div className="walkthrough-body" aria-live="polite"><div><small>Example call · Step {step+1} of 6</small><h2>{journey[step][1]}</h2><p>{journey[step][2]}</p></div><Example step={step}/></div>
      <div className="walk-controls"><button disabled={step===0} onClick={()=>setStep(step-1)}>← Previous</button><button onClick={()=>setStep(step===5?0:step+1)}>{step===5?'Replay example ↺':'Next step →'}</button></div>
    </section>
    <details className="technical-notes"><summary>Explore the technical architecture</summary>
    <div className="arch-stages">
      {pipeline.map(({ title, handoff, steps }, index) => (
        <details className="arch-stage" key={title}>
          <summary>
            <span className="arch-number">{String(index + 1).padStart(2, '0')}</span>
            <span><strong>{title}</strong><small>{handoff}</small></span>
          </summary>
          <div className="arch-steps">
            {steps.map(([label, description]) => (
              <details key={label}><summary>{label}</summary><p>{description}</p></details>
            ))}
          </div>
        </details>
      ))}
    </div>
    <section className="panel"><h2>How progress reaches the dashboard</h2>
      <p>The worker updates job.json as it moves between stages. The dashboard requests the audit list about every three seconds. A failure leaves the job at the stage that failed. On server restart, queued or processing jobs are marked failed so you can upload the recording again.</p>
    </section></details>
  </article>
}
