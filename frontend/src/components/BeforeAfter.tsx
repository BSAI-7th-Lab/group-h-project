import {useState,type ReactNode} from 'react';
export default function BeforeAfter({before,after,label="Synthetic fabric sample"}:{before:ReactNode;after:ReactNode;label?:string}){
 const [pos,setPos]=useState(50);
 return <div className="comparison"><div className="ba"><div className="layer">{after}</div><div className="layer" style={{clipPath:`inset(0 ${100-pos}% 0 0)`}}>{before}</div><div className="handle" style={{left:pos+'%'}}><span>‹ ›</span></div><span className="image-tag left">INPUT</span><span className="image-tag right">PROCESSED PREVIEW</span><input aria-label="Before and after comparison" className="comparison-input" type="range" min="0" max="100" value={pos} onChange={e=>setPos(+e.target.value)}/></div><div className="comparison-caption"><span><i/>{label}</span><span>Drag to compare</span></div></div>
}
