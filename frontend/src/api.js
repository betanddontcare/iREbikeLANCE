// The page started with "npm start" has its own address (port 3000); otherwise it comes from the backend itself
export const API_URL = process.env.REACT_APP_API_URL ?? (window.location.port === '3000' ? 'http://localhost:5000' : '');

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

export const deleteJson = async (path) => {
  const response = await fetch(`${API_URL}/api/${path}`, { method: 'DELETE' });
  if (!response.ok) throw new Error(await errorFrom(response));
  return response.json();
};

// Save a file made in the browser on this computer
export const saveFile = (blob, name) => {
  const url = window.URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = name;
  document.body.appendChild(link);
  link.click();
  link.remove();
  window.URL.revokeObjectURL(url);
};

export const downloadFile = async (path, name) => {
  const response = await fetch(`${API_URL}/api/${path}`);
  if (!response.ok) throw new Error(await errorFrom(response));
  saveFile(await response.blob(), name);
};

// Save a trained agent (model, normalization statistics, settings and results) on this computer
export const downloadRun = (runId) =>
  downloadFile(`model/download?run=${encodeURIComponent(runId)}`, `${runId}.zip`);
