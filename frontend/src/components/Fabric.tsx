export default function Fabric({noise=0,defect=false,variant='Denoising',processed=false}:{noise?:number;defect?:boolean;variant?:string;processed?:boolean}){
 const filter=processed?(variant==='Enhancement'?'contrast(1.18) brightness(1.06)':variant==='Sharpening'?'contrast(1.12)':'none'):'none';
 return <div className="fabric-wrap"><img className="fabric-image" src={defect?'/fabric-defect.png':'/fabric-clean.png'} alt={defect?'Synthetic woven fabric with two example defects':'Synthetic blue-grey woven fabric sample'} style={{filter}}/>{noise>0&&<div className="noise-texture" style={{opacity:noise}}/>}</div>
}
