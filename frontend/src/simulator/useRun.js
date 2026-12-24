import { useCallback, useEffect, useRef, useState } from 'react';
import { deleteJson, getJson, postJson } from '../api';

const WORKING = ['waiting', 'running'];

// One run of simulations in the backend: start it, follow it and stop it.
// `run` is the last finished one, `progress` the one that works now
const useRun = () => {
  const [run, setRun] = useState(null);
  const [progress, setProgress] = useState(null);
  const [error, setError] = useState(null);
  const key = useRef(null);
  const timer = useRef(null);

  const follow = useCallback(async (id, failures = 0) => {
    if (key.current !== id) return;
    try {
      const state = await getJson(`simulator/runs/${id}`);
      if (key.current !== id) return;
      if (WORKING.includes(state.status)) {
        setProgress(state);
        timer.current = setTimeout(() => follow(id), 400);
        return;
      }
      setProgress(null);
      key.current = null;
      if (state.status === 'done') setRun(state);
      if (state.status === 'error') setError(state.error);
    } catch (problem) {
      if (key.current !== id) return;
      if (failures < 5) { // the backend may be busy for a moment
        timer.current = setTimeout(() => follow(id, failures + 1), 1000);
        return;
      }
      setProgress(null);
      key.current = null;
      setError(problem.message);
    }
  }, []);

  const start = useCallback(async (request) => {
    setError(null);
    setProgress({ done: 0, total: 0, status: 'waiting' });
    try {
      const { id } = await postJson('simulator/runs', request);
      key.current = id;
      follow(id);
    } catch (problem) {
      setProgress(null);
      setError(problem.message === 'Failed to fetch' ? 'The backend does not answer. Is it running?' : problem.message);
    }
  }, [follow]);

  const stop = useCallback(async () => {
    if (key.current) await deleteJson(`simulator/runs/${key.current}`).catch(() => {});
  }, []);

  useEffect(() => () => {
    key.current = null;
    clearTimeout(timer.current);
  }, []);

  return { run, progress, error, start, stop, setError };
};

export default useRun;
