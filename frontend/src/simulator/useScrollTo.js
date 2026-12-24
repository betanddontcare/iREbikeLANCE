import { useEffect, useRef } from 'react';

// On a narrow screen results are below the settings, so the page moves to them when they come
const useScrollTo = (run) => {
  const ref = useRef(null);
  const shown = useRef(run?.id); // results that were there before the page was opened
  useEffect(() => {
    if (run && run.id !== shown.current && window.innerWidth < 1024) ref.current?.scrollIntoView?.({ behavior: 'smooth' });
    shown.current = run?.id;
  }, [run]);
  return ref;
};

export default useScrollTo;
