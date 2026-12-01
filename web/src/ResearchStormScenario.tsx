import {useState} from 'react';
import type {ResearchPlan} from './api';
export default function ResearchStormScenario({disabled,onPrepare,onInvalidate}:{disabled:boolean;onPrepare:(plan:ResearchPlan)=>void;onInvalidate:()=>void}){
 const [rain,setRain]=useState('50'),[cn,setCn]=useState('75'),[duration,setDuration]=useState('3600'),[steps,setSteps]=useState('100'),[weights,setWeights]=useState('1,2,1'),[error,setError]=useState('');
 const update=(set:(s:string)=>void,value:string)=>{set(value);setError('');onInvalidate();};
 return <details><summary>Offline storm scenario</summary><fieldset disabled={disabled}>
 <p>Closed-domain diffusive-wave screening with cumulative SCS runoff. Temporal weights describe equal-duration rainfall bins. This scenario does not provide an operational flood forecast.</p>
 {([['Event rainfall (mm)',rain,setRain],['Event curve number',cn,setCn],['Storm duration (seconds)',duration,setDuration],['Storm numerical steps',steps,setSteps]] as const).map(([label,value,set])=><label key={label}>{label}<input type="number" step="any" value={value} onChange={e=>update(set,e.target.value)}/></label>)}
 <label>Equal-duration rainfall weights<input value={weights} onChange={e=>update(setWeights,e.target.value)}/></label>
 <button type="button" onClick={()=>{
  const values=[Number(rain),Number(cn),Number(duration),Number(steps)],shape=weights.split(',').map(v=>Number(v.trim()));
  if(values.some(v=>!Number.isFinite(v))||values[0]<0||values[0]>1000||values[1]<1||values[1]>100||values[2]<1||values[2]>86400||!Number.isInteger(values[3])||values[3]<10||values[3]>2000||shape.length>48||shape.some(v=>!Number.isFinite(v)||v<0)||shape.reduce((a,b)=>a+b,0)<=0){setError('Specify valid rainfall, curve number, duration, 10–2000 steps and positive-total nonnegative rainfall weights.');return;}
  onPrepare({title:'Offline storm timing and conservative routing',steps:[{id:'storm',tool:'hydrology_diffusive_wave',depends_on:[],params:{rainfall_mm:values[0],curve_number:values[1],duration_s:values[2],steps:values[3],runoff_timing:'cumulative_scs',rainfall_weights:shape}}]});
 }}>Prepare storm scenario for review</button>{error&&<p role="alert">{error}</p>}
 </fieldset></details>;
}
