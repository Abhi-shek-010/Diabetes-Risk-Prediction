import { useEffect, useState } from 'react';

const artifactCache = new Map();
const inFlightCache = new Map();

function getArtifactsBaseUrl() {
  const base = import.meta.env.BASE_URL || '/';
  return base.endsWith('/') ? `${base}artifacts/` : `${base}/artifacts/`;
}

export async function fetchArtifact(filename) {
  if (artifactCache.has(filename)) {
    return artifactCache.get(filename);
  }
  if (inFlightCache.has(filename)) {
    return inFlightCache.get(filename);
  }

  const promise = fetch(`${getArtifactsBaseUrl()}${filename}`)
    .then(async (res) => {
      if (!res.ok) {
        throw new Error(`Failed to load ${filename} (HTTP ${res.status})`);
      }
      const data = await res.json();
      artifactCache.set(filename, data);
      inFlightCache.delete(filename);
      return data;
    })
    .catch((err) => {
      inFlightCache.delete(filename);
      throw err;
    });

  inFlightCache.set(filename, promise);
  return promise;
}

export function useArtifacts(filenames) {
  const key = filenames.join('|');
  const [state, setState] = useState(() => {
    const allCached = filenames.every((f) => artifactCache.has(f));
    if (allCached) {
      const data = {};
      for (const f of filenames) data[f] = artifactCache.get(f);
      return { data, loading: false, error: null };
    }
    return { data: {}, loading: true, error: null };
  });

  useEffect(() => {
    let active = true;
    const allCached = filenames.every((f) => artifactCache.has(f));
    if (allCached) {
      const data = {};
      for (const f of filenames) data[f] = artifactCache.get(f);
      setState({ data, loading: false, error: null });
      return () => {
        active = false;
      };
    }

    setState((prev) => ({ ...prev, loading: true, error: null }));
    Promise.all(filenames.map((f) => fetchArtifact(f)))
      .then((results) => {
        if (!active) return;
        const data = {};
        filenames.forEach((f, idx) => {
          data[f] = results[idx];
        });
        setState({ data, loading: false, error: null });
      })
      .catch((err) => {
        if (!active) return;
        setState({ data: {}, loading: false, error: err.message || 'Artifact fetch failed' });
      });

    return () => {
      active = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);

  return state;
}
