import { useEffect, useRef, useState } from "react";

const MAX_CONCURRENT = 6;
const ADJACENT_ROW_PIXELS = 140;
type DiagramRequest = {
  element: HTMLElement;
  url: string;
  complete: (image: Blob | null) => void;
  signal: AbortSignal;
};

const pending = new Set<DiagramRequest>();
let running = 0;

function distanceFromViewport(request: DiagramRequest): number {
  const { top, bottom } = request.element.getBoundingClientRect();
  return Math.max(0, top - window.innerHeight, -bottom);
}

function schedule(): void {
  while (running < MAX_CONCURRENT && pending.size) {
    const next = [...pending].sort(
      (left, right) => distanceFromViewport(left) - distanceFromViewport(right),
    )[0];
    pending.delete(next);
    running++;
    void fetch(next.url, { signal: next.signal })
      .then((response) => (response.ok ? response.blob() : null))
      .then(next.complete, () => next.complete(null))
      .finally(() => {
        running--;
        schedule();
      });
  }
}

export function DiagramPreview({
  url,
  label,
  tile,
}: {
  url: string;
  label: string;
  tile?: boolean;
}) {
  const anchor = useRef<HTMLDivElement>(null);
  const [loaded, setLoaded] = useState<string | null>(null);
  const [failed, setFailed] = useState(false);
  const [retry, setRetry] = useState(0);
  useEffect(() => {
    const element = anchor.current;
    if (!element) return;
    const controller = new AbortController();
    let objectUrl: string | null = null;
    const request = {
      element,
      url,
      signal: controller.signal,
      complete: (image: Blob | null) => {
        if (controller.signal.aborted) return;
        objectUrl = image ? URL.createObjectURL(image) : null;
        setLoaded(objectUrl);
        setFailed(!objectUrl);
      },
    };
    const observer = new IntersectionObserver(
      ([entry]) => {
        if (entry.isIntersecting) {
          pending.add(request);
          requestAnimationFrame(schedule);
          observer.disconnect();
        }
      },
      { rootMargin: `${ADJACENT_ROW_PIXELS}px 0px` },
    );
    observer.observe(element);
    return () => {
      controller.abort();
      if (objectUrl) URL.revokeObjectURL(objectUrl);
      pending.delete(request);
      observer.disconnect();
    };
  }, [url, retry]);
  return (
    <div ref={anchor} className={tile ? "tile-preview" : "grid-preview"}>
      {loaded ? (
        <img
          className={tile ? "tile-diagram" : "thumbnail"}
          decoding="async"
          src={loaded}
          onError={() => {
            setLoaded(null);
            setFailed(true);
          }}
          alt={label}
        />
      ) : (
        <div className={tile ? "tile-placeholder" : "diagram-status"}>
          {failed ? (
            <button
              onClick={(event) => {
                event.preventDefault();
                event.stopPropagation();
                setLoaded(null);
                setFailed(false);
                setRetry((previous) => previous + 1);
              }}
            >
              Retry diagram
            </button>
          ) : (
            "Loading diagram…"
          )}
        </div>
      )}
    </div>
  );
}
