import { useCallback, useEffect, useState } from "react";

import axios from "axios";

const API = "http://127.0.0.1:8000";
const riskColor = l => l==="danger"?"#D85A30":l==="warning"?"#BA7517":"#1D9E75";

const DEFAULTS = {
  Age:35, Income:60000, LoanAmount:150000, CreditScore:620,
  MonthsEmployed:36, NumCreditLines:3, InterestRate:12.5,
  LoanTerm:36, DTIRatio:0.45, Education:0, EmploymentType:0,
  MaritalStatus:1, HasMortgage:0, HasDependents:0, LoanPurpose:1, HasCoSigner:0,
};

// ── Gauge ──────────────────────────────────────────────────────────────
function Gauge({ score, level }) {
  const color = riskColor(level);
  const clamp = Math.min(Math.max(score, 0), 100);
  const angle = (clamp / 100) * 180;
  const r = 65, cx = 100, cy = 90;
  const toXY = a => {
    const rad = (a - 180) * (Math.PI / 180);
    return [cx + r * Math.cos(rad), cy + r * Math.sin(rad)];
  };
  const [sx, sy] = toXY(0);
  const [ex, ey] = toXY(angle);
  const large = angle > 90 ? 1 : 0;
  return (
    <div style={{ textAlign: "center", margin: "8px 0" }}>
      <svg viewBox="0 0 200 100" width="180" height="90">
        <path d={`M ${cx-r} ${cy} A ${r} ${r} 0 0 1 ${cx+r} ${cy}`}
          fill="none" stroke="#EFEFEF" strokeWidth="14" strokeLinecap="round"/>
        <path d={`M ${sx.toFixed(1)} ${sy.toFixed(1)} A ${r} ${r} 0 ${large} 1 ${ex.toFixed(1)} ${ey.toFixed(1)}`}
          fill="none" stroke={color} strokeWidth="14" strokeLinecap="round"/>
        <circle cx={ex.toFixed(1)} cy={ey.toFixed(1)} r="5" fill={color}/>
        <text x="100" y="82" textAnchor="middle" fontSize="22" fontWeight="700" fill={color}>{score}%</text>
      </svg>
      <div style={{ fontSize: 12, fontWeight: 600, color, marginTop: 2 }}>
        {level==="danger"?"HIGH RISK":level==="warning"?"MODERATE RISK":"LOW RISK"}
      </div>
    </div>
  );
}

// ── Field ──────────────────────────────────────────────────────────────
function Field({ label, name, options, form, setForm }) {
  const inp = { padding:"7px 10px", borderRadius:6, border:"0.5px solid #CCC", fontSize:13, outline:"none", background:"#FAFAFA", width:"100%", boxSizing:"border-box" };
  return (
    <div style={{ display:"flex", flexDirection:"column", gap:4 }}>
      <label style={{ fontSize:11, color:"#555", fontWeight:500 }}>{label}</label>
      {options ? (
        <select style={inp} value={form[name]}
          onChange={e => setForm(p => ({ ...p, [name]: Number(e.target.value) }))}>
          {options.map(([v,t]) => <option key={v} value={v}>{t}</option>)}
        </select>
      ) : (
        <input style={inp} type="number" value={form[name]}
          onChange={e => setForm(p => ({ ...p, [name]: Number(e.target.value) }))}/>
      )}
    </div>
  );
}

// ── What-If Slider ─────────────────────────────────────────────────────
function WhatIfSlider({ label, name, min, max, step, form, setForm, format }) {
  const val = form[name];
  const pct = ((val - min) / (max - min)) * 100;
  return (
    <div style={{ marginBottom: 16 }}>
      <div style={{ display:"flex", justifyContent:"space-between", marginBottom:4 }}>
        <span style={{ fontSize:12, color:"#555", fontWeight:500 }}>{label}</span>
        <span style={{ fontSize:12, fontWeight:700, color:"#26215C" }}>{format ? format(val) : val}</span>
      </div>
      <div style={{ position:"relative", height:6, background:"#EFEFEF", borderRadius:3 }}>
        <div style={{ position:"absolute", left:0, top:0, height:6,
          width:`${pct}%`, background:"#534AB7", borderRadius:3, transition:"width 0.15s" }}/>
        <input type="range" min={min} max={max} step={step} value={val}
          onChange={e => setForm(p => ({ ...p, [name]: Number(e.target.value) }))}
          style={{ position:"absolute", top:-4, left:0, width:"100%", opacity:0,
            cursor:"pointer", height:14, margin:0 }}/>
        <div style={{ position:"absolute", top:-4, left:`calc(${pct}% - 7px)`,
          width:14, height:14, borderRadius:"50%", background:"#534AB7",
          border:"2px solid white", boxShadow:"0 1px 3px rgba(0,0,0,0.2)",
          transition:"left 0.15s", pointerEvents:"none" }}/>
      </div>
      <div style={{ display:"flex", justifyContent:"space-between", marginTop:2 }}>
        <span style={{ fontSize:10, color:"#AAA" }}>{format ? format(min) : min}</span>
        <span style={{ fontSize:10, color:"#AAA" }}>{format ? format(max) : max}</span>
      </div>
    </div>
  );
}

const sec = { fontSize:11, fontWeight:600, color:"#888", textTransform:"uppercase", letterSpacing:"0.05em", margin:"14px 0 8px" };
const tabBtn = (active) => ({
  padding:"8px 20px", borderRadius:8, border:"0.5px solid",
  borderColor: active ? "#534AB7" : "#DDD",
  background: active ? "#EEEDFE" : "#fff",
  color: active ? "#3C3489" : "#888",
  fontSize:13, fontWeight: active ? 600 : 400, cursor:"pointer"
});

// ── Main App ───────────────────────────────────────────────────────────
export default function App() {
  const [form, setForm]         = useState(DEFAULTS);
  const [result, setResult]     = useState(null);
  const [loading, setLoading]   = useState(false);
  const [error, setError]       = useState(null);
  const [tab, setTab]           = useState("assess");   // "assess" | "whatif"
  const [wiForm, setWiForm]     = useState(DEFAULTS);
  const [wiResult, setWiResult] = useState(null);
  const [wiLoading, setWiLoading] = useState(false);

  // ── Assess ──
  const assess = async () => {
    setLoading(true); setError(null); setResult(null);
    try { const res = await axios.post(`${API}/predict`, form); setResult(res.data); }
    catch { setError("Cannot reach API. Make sure backend is running on port 8000."); }
    setLoading(false);
  };

  // ── What-if: auto-call on slider change (debounced 400ms) ──
  const fetchWhatIf = useCallback(async (data) => {
    setWiLoading(true);
    try { const res = await axios.post(`${API}/predict`, data); setWiResult(res.data); }
    catch { }
    setWiLoading(false);
  }, []);

  useEffect(() => {
    if (tab !== "whatif") return;
    const t = setTimeout(() => fetchWhatIf(wiForm), 400);
    return () => clearTimeout(t);
  }, [wiForm, tab, fetchWhatIf]);

  const color  = result ? riskColor(result.risk_level) : "#534AB7";
  const wiColor = wiResult ? riskColor(wiResult.risk_level) : "#534AB7";

  return (
    <div style={{ minHeight:"100vh", background:"#F4F5F7", fontFamily:"system-ui,sans-serif" }}>

      {/* Header */}
      <div style={{ background:"#26215C", padding:"16px 24px" }}>
        <div style={{ maxWidth:1200, margin:"0 auto", display:"flex", alignItems:"center", gap:12 }}>
          <span style={{ fontSize:26 }}>📊</span>
          <div>
            <div style={{ color:"#EEEDFE", fontSize:18, fontWeight:600 }}>SME Loan Risk Assessor</div>
            <div style={{ color:"#AFA9EC", fontSize:12, marginTop:2 }}>Explainable AI · Indian MSME Credit Risk</div>
          </div>
        </div>
      </div>

      {/* Tabs */}
      <div style={{ maxWidth:1200, margin:"20px auto 0", padding:"0 16px", display:"flex", gap:8 }}>
        <button style={tabBtn(tab==="assess")} onClick={() => setTab("assess")}>
          🏦 Loan Assessment
        </button>
        <button style={tabBtn(tab==="whatif")} onClick={() => { setTab("whatif"); fetchWhatIf(wiForm); }}>
          🎛 What-If Simulator
        </button>
      </div>

      <div style={{ maxWidth:1200, margin:"16px auto", padding:"0 16px" }}>

        {/* ══ TAB 1 — ASSESS ══ */}
        {tab === "assess" && (
          <div style={{ display:"grid", gridTemplateColumns:"1fr 1fr", gap:16 }}>

            {/* Form */}
            <div style={{ background:"#fff", borderRadius:12, padding:24, border:"0.5px solid #E0E0E0", boxShadow:"0 1px 4px rgba(0,0,0,0.06)" }}>
              <div style={{ fontSize:15, fontWeight:600, color:"#26215C", marginBottom:16, paddingBottom:12, borderBottom:"0.5px solid #EFEFEF" }}>
                Loan Application Details
              </div>

              <div style={sec}>Business & Applicant</div>
              <div style={{ display:"grid", gridTemplateColumns:"1fr 1fr", gap:"8px 16px" }}>
                <Field label="Age (years)"      name="Age"            form={form} setForm={setForm}/>
                <Field label="Annual Income"    name="Income"         form={form} setForm={setForm}/>
                <Field label="Months Employed"  name="MonthsEmployed" form={form} setForm={setForm}/>
                <Field label="Education"        name="Education"      form={form} setForm={setForm}
                  options={[[0,"Bachelor's"],[1,"High School"],[2,"Master's"],[3,"PhD"]]}/>
                <Field label="Employment Type"  name="EmploymentType" form={form} setForm={setForm}
                  options={[[0,"Full-time"],[1,"Part-time"],[2,"Self-employed"],[3,"Unemployed"]]}/>
                <Field label="Marital Status"   name="MaritalStatus"  form={form} setForm={setForm}
                  options={[[0,"Divorced"],[1,"Married"],[2,"Single"]]}/>
              </div>

              <div style={sec}>Loan Details</div>
              <div style={{ display:"grid", gridTemplateColumns:"1fr 1fr", gap:"8px 16px" }}>
                <Field label="Loan Amount (Rs.)" name="LoanAmount"   form={form} setForm={setForm}/>
                <Field label="Interest Rate (%)" name="InterestRate" form={form} setForm={setForm}/>
                <Field label="Loan Term (months)"name="LoanTerm"     form={form} setForm={setForm}/>
                <Field label="Loan Purpose"      name="LoanPurpose"  form={form} setForm={setForm}
                  options={[[0,"Auto"],[1,"Business"],[2,"Education"],[3,"Home"],[4,"Other"]]}/>
                <Field label="Has Co-Signer"     name="HasCoSigner"  form={form} setForm={setForm}
                  options={[[0,"No"],[1,"Yes"]]}/>
                <Field label="Has Mortgage"      name="HasMortgage"  form={form} setForm={setForm}
                  options={[[0,"No"],[1,"Yes"]]}/>
              </div>

              <div style={sec}>Financial Health</div>
              <div style={{ display:"grid", gridTemplateColumns:"1fr 1fr", gap:"8px 16px" }}>
                <Field label="Credit Score"    name="CreditScore"    form={form} setForm={setForm}/>
                <Field label="DTI Ratio (0-1)" name="DTIRatio"       form={form} setForm={setForm}/>
                <Field label="Credit Lines"    name="NumCreditLines" form={form} setForm={setForm}/>
                <Field label="Has Dependents"  name="HasDependents"  form={form} setForm={setForm}
                  options={[[0,"No"],[1,"Yes"]]}/>
              </div>

              <button
                style={{ width:"100%", marginTop:20, padding:"12px 0", borderRadius:8,
                  background:"#534AB7", color:"#fff", fontSize:14, fontWeight:600,
                  border:"none", cursor:"pointer", opacity:loading?0.6:1 }}
                onClick={assess} disabled={loading}>
                {loading ? "Analysing..." : "Assess Loan Risk"}
              </button>
              {error && <div style={{ marginTop:10, padding:"10px 12px", background:"#FEE8E4", borderRadius:8, fontSize:12, color:"#8C1C1C" }}>{error}</div>}
            </div>

            {/* Result */}
            <div style={{ background:"#fff", borderRadius:12, padding:24, border:"0.5px solid #E0E0E0", boxShadow:"0 1px 4px rgba(0,0,0,0.06)" }}>
              <div style={{ fontSize:15, fontWeight:600, color:"#26215C", marginBottom:16, paddingBottom:12, borderBottom:"0.5px solid #EFEFEF" }}>
                Risk Assessment Result
              </div>

              {!result && !loading && (
                <div style={{ display:"flex", flexDirection:"column", alignItems:"center", justifyContent:"center", minHeight:300, gap:12 }}>
                  <div style={{ fontSize:48 }}>🏦</div>
                  <div style={{ fontSize:14, color:"#888", textAlign:"center", lineHeight:1.6 }}>
                    Fill in the loan details and click<br/><strong>Assess Loan Risk</strong> to see the result
                  </div>
                </div>
              )}

              {loading && (
                <div style={{ display:"flex", flexDirection:"column", alignItems:"center", justifyContent:"center", minHeight:300, gap:12 }}>
                  <div style={{ fontSize:48 }}>⏳</div>
                  <div style={{ fontSize:14, color:"#888" }}>Analysing risk factors...</div>
                </div>
              )}

              {result && (
                <>
                  <Gauge score={result.risk_score} level={result.risk_level}/>
                  <div style={{ borderRadius:8, padding:"10px 14px", fontSize:13, textAlign:"center",
                    marginBottom:8, background:color+"18", border:`1px solid ${color}` }}>
                    <span style={{ color, fontWeight:600 }}>
                      {result.risk_level==="danger" ? "⚠ High Risk — Recommend rejection or collateral"
                       : result.risk_level==="warning" ? "◉ Moderate Risk — Further review advised"
                       : "✓ Low Risk — Recommend approval"}
                    </span>
                  </div>

                  <div style={sec}>Top Risk Factors (XAI Explanation)</div>
                  {result.explanation.map((r,i) => (
                    <div key={i} style={{ display:"flex", alignItems:"center", gap:10, padding:"10px 0", borderBottom:"0.5px solid #F0F0F0" }}>
                      <div style={{ width:22, height:22, borderRadius:"50%", background:"#EEEDFE", color:"#534AB7",
                        fontSize:11, fontWeight:700, display:"flex", alignItems:"center", justifyContent:"center", flexShrink:0 }}>{i+1}</div>
                      <div style={{ flex:1 }}>
                        <div style={{ fontSize:12, color:"#333", marginBottom:5 }}>{r.sentence}</div>
                        <div style={{ height:4, background:"#F0F0F0", borderRadius:2 }}>
                          <div style={{ height:4, borderRadius:2, transition:"width 0.5s",
                            width:`${Math.min(Math.abs(r.impact)*300,100)}%`,
                            background:r.direction==="increases"?"#D85A30":"#1D9E75" }}/>
                        </div>
                      </div>
                      <div style={{ fontSize:11, fontWeight:600, minWidth:50, textAlign:"right",
                        color:r.direction==="increases"?"#D85A30":"#1D9E75" }}>
                        {r.direction==="increases"?"↑ Risk":"↓ Risk"}
                      </div>
                    </div>
                  ))}

                  <div style={{ background:"#EEEDFE", borderRadius:8, padding:"12px 14px", marginTop:14 }}>
                    <div style={{ fontSize:11, fontWeight:600, color:"#534AB7", textTransform:"uppercase", letterSpacing:"0.04em", marginBottom:6 }}>AI Summary</div>
                    <div style={{ fontSize:12, color:"#26215C", lineHeight:1.6 }}>{result.summary}</div>
                  </div>

                  <button style={{ width:"100%", marginTop:12, padding:"10px 0", borderRadius:8,
                    background:"#F4F5F7", color:"#534AB7", fontSize:13, fontWeight:500,
                    border:"0.5px solid #CCC", cursor:"pointer" }}
                    onClick={() => { setResult(null); setForm(DEFAULTS); }}>
                    Assess Another Loan
                  </button>
                </>
              )}
            </div>
          </div>
        )}

        {/* ══ TAB 2 — WHAT-IF SIMULATOR ══ */}
        {tab === "whatif" && (
          <div style={{ display:"grid", gridTemplateColumns:"1fr 1fr", gap:16 }}>

            {/* Sliders */}
            <div style={{ background:"#fff", borderRadius:12, padding:24, border:"0.5px solid #E0E0E0", boxShadow:"0 1px 4px rgba(0,0,0,0.06)" }}>
              <div style={{ fontSize:15, fontWeight:600, color:"#26215C", marginBottom:4, paddingBottom:12, borderBottom:"0.5px solid #EFEFEF" }}>
                🎛 What-If Simulator
              </div>
              <div style={{ fontSize:12, color:"#888", marginBottom:16 }}>
                Move the sliders to see how each factor changes the risk score in real time.
              </div>

              <div style={sec}>Financial Factors</div>
              <WhatIfSlider label="Credit Score"      name="CreditScore"  min={300} max={850} step={10}
                form={wiForm} setForm={setWiForm} format={v=>`${v}`}/>
              <WhatIfSlider label="Annual Income (Rs.)" name="Income"     min={10000} max={200000} step={5000}
                form={wiForm} setForm={setWiForm} format={v=>`Rs.${v.toLocaleString()}`}/>
              <WhatIfSlider label="DTI Ratio"         name="DTIRatio"     min={0.1} max={1.0} step={0.05}
                form={wiForm} setForm={setWiForm} format={v=>v.toFixed(2)}/>

              <div style={sec}>Loan Factors</div>
              <WhatIfSlider label="Loan Amount (Rs.)" name="LoanAmount"   min={10000} max={500000} step={10000}
                form={wiForm} setForm={setWiForm} format={v=>`Rs.${v.toLocaleString()}`}/>
              <WhatIfSlider label="Interest Rate (%)" name="InterestRate" min={5} max={25} step={0.5}
                form={wiForm} setForm={setWiForm} format={v=>`${v}%`}/>
              <WhatIfSlider label="Loan Term (months)"name="LoanTerm"     min={12} max={84} step={6}
                form={wiForm} setForm={setWiForm} format={v=>`${v} mo`}/>

              <div style={sec}>Applicant Factors</div>
              <WhatIfSlider label="Age"               name="Age"          min={20} max={70} step={1}
                form={wiForm} setForm={setWiForm} format={v=>`${v} yrs`}/>
              <WhatIfSlider label="Months Employed"   name="MonthsEmployed" min={0} max={120} step={6}
                form={wiForm} setForm={setWiForm} format={v=>`${v} mo`}/>

              <button style={{ width:"100%", marginTop:8, padding:"10px 0", borderRadius:8,
                background:"#F4F5F7", color:"#534AB7", fontSize:13, fontWeight:500,
                border:"0.5px solid #CCC", cursor:"pointer" }}
                onClick={() => setWiForm(DEFAULTS)}>
                Reset to Defaults
              </button>
            </div>

            {/* Live Result */}
            <div style={{ background:"#fff", borderRadius:12, padding:24, border:"0.5px solid #E0E0E0", boxShadow:"0 1px 4px rgba(0,0,0,0.06)" }}>
              <div style={{ fontSize:15, fontWeight:600, color:"#26215C", marginBottom:16, paddingBottom:12, borderBottom:"0.5px solid #EFEFEF" }}>
                Live Risk Result {wiLoading && <span style={{ fontSize:11, color:"#AAA", fontWeight:400 }}>updating...</span>}
              </div>

              {!wiResult && (
                <div style={{ display:"flex", flexDirection:"column", alignItems:"center", justifyContent:"center", minHeight:300, gap:12 }}>
                  <div style={{ fontSize:48 }}>⏳</div>
                  <div style={{ fontSize:14, color:"#888" }}>Loading...</div>
                </div>
              )}

              {wiResult && (
                <>
                  <Gauge score={wiResult.risk_score} level={wiResult.risk_level}/>

                  <div style={{ borderRadius:8, padding:"10px 14px", fontSize:13, textAlign:"center",
                    marginBottom:8, background:wiColor+"18", border:`1px solid ${wiColor}` }}>
                    <span style={{ color:wiColor, fontWeight:600 }}>
                      {wiResult.risk_level==="danger" ? "⚠ High Risk — Recommend rejection or collateral"
                       : wiResult.risk_level==="warning" ? "◉ Moderate Risk — Further review advised"
                       : "✓ Low Risk — Recommend approval"}
                    </span>
                  </div>

                  <div style={sec}>Live XAI Explanation</div>
                  {wiResult.explanation.map((r,i) => (
                    <div key={i} style={{ display:"flex", alignItems:"center", gap:10, padding:"10px 0", borderBottom:"0.5px solid #F0F0F0" }}>
                      <div style={{ width:22, height:22, borderRadius:"50%", background:"#EEEDFE", color:"#534AB7",
                        fontSize:11, fontWeight:700, display:"flex", alignItems:"center", justifyContent:"center", flexShrink:0 }}>{i+1}</div>
                      <div style={{ flex:1 }}>
                        <div style={{ fontSize:12, color:"#333", marginBottom:5 }}>{r.sentence}</div>
                        <div style={{ height:4, background:"#F0F0F0", borderRadius:2 }}>
                          <div style={{ height:4, borderRadius:2, transition:"width 0.5s",
                            width:`${Math.min(Math.abs(r.impact)*300,100)}%`,
                            background:r.direction==="increases"?"#D85A30":"#1D9E75" }}/>
                        </div>
                      </div>
                      <div style={{ fontSize:11, fontWeight:600, minWidth:50, textAlign:"right",
                        color:r.direction==="increases"?"#D85A30":"#1D9E75" }}>
                        {r.direction==="increases"?"↑ Risk":"↓ Risk"}
                      </div>
                    </div>
                  ))}

                  <div style={{ background:"#EEEDFE", borderRadius:8, padding:"12px 14px", marginTop:14 }}>
                    <div style={{ fontSize:11, fontWeight:600, color:"#534AB7", textTransform:"uppercase", letterSpacing:"0.04em", marginBottom:6 }}>AI Summary</div>
                    <div style={{ fontSize:12, color:"#26215C", lineHeight:1.6 }}>{wiResult.summary}</div>
                  </div>
                </>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}