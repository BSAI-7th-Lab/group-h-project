import type { CSSProperties } from 'react';
const paths: Record<string, string> = {
 grid:'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z',
 sliders:'M4 7h8m4 0h4M4 17h2m4 0h10M12 4v6M6 14v6',
 scan:'M8 3H5a2 2 0 0 0-2 2v3m13-5h3a2 2 0 0 1 2 2v3M3 16v3a2 2 0 0 0 2 2h3m8 0h3a2 2 0 0 0 2-2v-3M7 12h10M12 7v10',
 layers:'m12 3 10 5-10 5L2 8l10-5ZM2 12l10 5 10-5M2 16l10 5 10-5',
 activity:'M3 12h4l3-8 4 16 3-8h4',
 users:'M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2M16 4a4 4 0 0 1 0 8m6 9v-2a4 4 0 0 0-3-3.87M13 7a4 4 0 1 1-8 0 4 4 0 0 1 8 0Z',
 chevron:'m9 5 7 7-7 7',play:'m9 5 11 7-11 7V5Z',check:'m5 12 4 4L19 6',
 upload:'M12 16V3m-5 5 5-5 5 5M4 16v4h16v-4',download:'M12 3v13m-5-5 5 5 5-5M4 17v4h16v-4',
 image:'M3 3h18v18H3zM3 17l6-6 5 5 3-3 4 4M8 7h.01',
 close:'m6 6 12 12M6 18 18 6',info:'M12 11v6m0-10h.01M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0Z',
 spark:'m12 3 2.7 6.3L21 12l-6.3 2.7L12 21l-2.7-6.3L3 12l6.3-2.7L12 3Z',
 clock:'M12 7v5l3 2M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0Z',
 reset:'M3 10a9 9 0 1 1 2 8M3 4v6h6',file:'M14 2H5v20h14V7l-5-5Zm0 0v6h5M8 13h8M8 17h5',
 code:'m8 7-5 5 5 5m8-10 5 5-5 5M14 4l-4 16', shield:'m12 3 8 3v6c0 5-8 9-8 9s-8-4-8-9V6l8-3Z',
 sun:'M12 8a4 4 0 1 1 0 8 4 4 0 0 1 0-8ZM12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5M17.5 17.5 19 19M5 19l1.5-1.5M17.5 6.5 19 5',
};
export default function Icon({ name, size=20, style, className='' }: {name:string;size?:number;style?:CSSProperties;className?:string}) {
 return <svg className={className} style={style} width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d={paths[name] || paths.grid}/></svg>;
}
export function Logo(){return <svg width="38" height="38" viewBox="0 0 40 40" fill="none" aria-hidden="true"><rect width="40" height="40" rx="12" fill="#bdfb62"/><path d="m11 13 9-5 9 5v14l-9 5-9-5V13Z" stroke="#18362a" strokeWidth="1.6"/><path d="m11 13 9 7 9-7M20 20v12M11 27l18-14M11 13l18 14" stroke="#18362a" strokeWidth="1.5"/><circle cx="20" cy="20" r="3.2" fill="#18362a"/></svg>}
