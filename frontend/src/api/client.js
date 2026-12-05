import axios from 'axios';

const api = axios.create({
  baseURL: import.meta.env.VITE_API_BASE_URL || '/api',
});

export function messageFor(error, fallback) {
  if (!error.response && error.code === 'ERR_NETWORK')
    return 'The server could not be reached. Check the connection and try again.';
  const detail = error.response?.data?.detail;
  if (typeof detail === 'string') return detail;
  if (Array.isArray(detail))
    return (
      detail
        .map((item) => item.msg)
        .filter(Boolean)
        .join(' ') || fallback
    );
  return fallback;
}

export default api;
