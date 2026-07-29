// Shared across all pages: keep the "engine:" badge in the nav bar
// accurate (BERT vs TF-IDF fallback) even on pages that don't render
// it server-side.
(async function syncEngineBadge() {
  const badge = document.getElementById('engineBadge');
  if (!badge) return;
  try {
    const res = await fetch('/api/health');
    const data = await res.json();
    badge.textContent = `engine: ${data.similarity_engine}`;
    badge.title = data.similarity_engine === 'bert'
      ? 'Scoring with BERT sentence embeddings'
      : 'BERT model unavailable -- scoring with TF-IDF fallback';
  } catch (e) {
    // Silent -- badge just keeps whatever was server-rendered.
  }
})();
