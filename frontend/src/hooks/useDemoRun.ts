import { useEffect, useRef, useState } from "react";
/** An animation clock for labelled demos; never represents backend work. */
export default function useDemoRun(steps = 30, interval = 45) {
  const [step, setStep] = useState(0),
    [running, setRunning] = useState(false);
  const count = useRef(0);
  useEffect(() => {
    if (!running) return;
    const timer = window.setInterval(() => {
      count.current += 1;
      setStep(count.current);
      if (count.current >= steps) setRunning(false);
    }, interval);
    return () => window.clearInterval(timer);
  }, [running, steps, interval]);
  const start = () => {
    count.current = 0;
    setStep(0);
    setRunning(true);
  };
  const reset = () => {
    count.current = 0;
    setStep(0);
    setRunning(false);
  };
  return {
    step,
    running,
    done: step >= steps,
    progress: Math.min(100, (step / steps) * 100),
    start,
    reset,
  };
}
