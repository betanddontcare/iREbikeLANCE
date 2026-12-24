export const API_URL = 'http://localhost:5000';

// Reason of a failed request: the backend sends a short error and often a longer message
const errorFrom = async (response) => {
  const answer = await response.json().catch(() => ({}));
  return [answer.error, answer.message].filter(Boolean).join('. ') || `Server error: ${response.status}`;
};

export const getJson = async (path) => {
  const response = await fetch(`${API_URL}/api/${path}`);
  if (!response.ok) throw new Error(await errorFrom(response));
  return response.json();
};

export const postJson = async (path, body) => {
  const response = await fetch(`${API_URL}/api/${path}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!response.ok) throw new Error(await errorFrom(response));
  return response.json();
};

// Save a trained agent (model, normalization statistics, settings and results) on this computer
export const downloadRun = async (runId) => {
  const response = await fetch(`${API_URL}/api/model/download?run=${encodeURIComponent(runId)}`);
  if (!response.ok) throw new Error(await errorFrom(response));
  const url = window.URL.createObjectURL(await response.blob());
  const link = document.createElement('a');
  link.href = url;
  link.download = `${runId}.zip`;
  document.body.appendChild(link);
  link.click();
  link.remove();
  window.URL.revokeObjectURL(url);
};
