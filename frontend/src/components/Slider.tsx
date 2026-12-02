import type {CSSProperties} from 'react';
export default function Slider({label,value,min,max,step=1,onChange,disabled=false}:{label:string;value:number;min:number;max:number;step?:number;onChange:(v:number)=>void;disabled?:boolean}){
 return <label className="field slider-field"><span>{label}<b>{value}</b></span><input style={{'--progress':(value-min)/(max-min)*100+'%'} as CSSProperties} disabled={disabled} type="range" value={value} min={min} max={max} step={step} onChange={e=>onChange(+e.target.value)}/><div className="range-labels"><small>{min}</small><small>{max}</small></div></label>
}
