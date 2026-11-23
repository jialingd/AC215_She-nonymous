// Screen-level error: the api is down, the pipeline has not run yet, or a request failed.
export default function LoadError({ error }) {
  return (
    <>
      <p className="err">Could not load data: {error?.message || String(error)}</p>
      <p className="muted">
        Is the pipeline finished? Try <code>just run</code> and check <code>docker compose logs api</code>.
      </p>
    </>
  );
}
