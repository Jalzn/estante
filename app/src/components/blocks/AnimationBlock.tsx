import { useCallback, useEffect, useRef, useState, type JSX } from 'react';
import type { AnimationBlock as AnimationBlockData } from '../../schema';
import { InlineRenderer } from '../InlineRenderer';
import type { BlockRenderContext } from './types';
import { usePrefersReducedMotion, useTheme } from './useTheme';
import { WidgetHost } from './WidgetHost';

export interface AnimationBlockProps {
  block: AnimationBlockData;
  context: BlockRenderContext;
}

function formatTimeSeconds(timeS: number): string {
  const total = Math.max(0, Math.floor(timeS));
  const mins = Math.floor(total / 60);
  const secs = total % 60;
  return `${mins}:${secs.toString().padStart(2, '0')}`;
}

export function AnimationBlock({
  block,
  context,
}: AnimationBlockProps): JSX.Element {
  const theme = useTheme();
  const prefersReducedMotion = usePrefersReducedMotion();
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const pendingSeekTimeRef = useRef<number | null>(null);
  const seekCleanupRef = useRef<(() => void) | null>(null);
  const [activeStepIndex, setActiveStepIndex] = useState<number>(0);
  const [allowReducedMotionVideo, setAllowReducedMotionVideo] =
    useState<boolean>(false);

  const steps = block.steps;
  const activeStep = steps?.[activeStepIndex];

  const seekVideoSafely = useCallback(
    (video: HTMLVideoElement, timeS: number): void => {
      if (seekCleanupRef.current) {
        seekCleanupRef.current();
        seekCleanupRef.current = null;
      }

      if (video.readyState >= 1) {
        video.currentTime = timeS;
        return;
      }

      const handleLoadedMetadata = () => {
        video.currentTime = timeS;
        seekCleanupRef.current = null;
      };

      video.addEventListener('loadedmetadata', handleLoadedMetadata, {
        once: true,
      });
      seekCleanupRef.current = () => {
        video.removeEventListener('loadedmetadata', handleLoadedMetadata);
      };
    },
    [],
  );

  useEffect(() => {
    const video = videoRef.current;
    const pendingTime = pendingSeekTimeRef.current;
    if (video && pendingTime !== null) {
      pendingSeekTimeRef.current = null;
      seekVideoSafely(video, pendingTime);
    }
  }, [allowReducedMotionVideo, prefersReducedMotion, seekVideoSafely]);

  useEffect(() => {
    return () => {
      if (seekCleanupRef.current) {
        seekCleanupRef.current();
        seekCleanupRef.current = null;
      }
    };
  }, []);

  const handleManimStepClick = (idx: number, timeS: number): void => {
    setActiveStepIndex(idx);
    if (prefersReducedMotion && !allowReducedMotionVideo) {
      pendingSeekTimeRef.current = timeS;
      setAllowReducedMotionVideo(true);
      return;
    }
    if (videoRef.current) {
      seekVideoSafely(videoRef.current, timeS);
    } else {
      pendingSeekTimeRef.current = timeS;
    }
  };

  const handleVideoTimeUpdate = (): void => {
    if (block.engine !== 'manim_video' || !block.steps || !videoRef.current) {
      return;
    }
    const current = videoRef.current.currentTime;
    let matchedIdx = 0;
    for (let i = 0; i < block.steps.length; i += 1) {
      const step = block.steps[i];
      if (step && current + 0.15 >= step.time_s) {
        matchedIdx = i;
      }
    }
    if (matchedIdx !== activeStepIndex) {
      setActiveStepIndex(matchedIdx);
    }
  };

  const renderStage = (): JSX.Element => {
    if (block.engine === 'manim_video') {
      const videoSrc = context.resolveAssetUrl(
        theme === 'dark' && block.src_dark ? block.src_dark : block.src,
      );
      const posterSrc = context.resolveAssetUrl(
        theme === 'dark' && block.poster_dark
          ? block.poster_dark
          : block.poster,
      );

      const showStaticPosterOnly =
        prefersReducedMotion && !allowReducedMotionVideo;

      return (
        <>
          <div className="animation-stage">
            {showStaticPosterOnly ? (
              <img
                className="animation-poster"
                src={posterSrc}
                alt={block.alt}
              />
            ) : (
              <video
                ref={videoRef}
                controls
                playsInline
                preload="metadata"
                src={videoSrc}
                poster={posterSrc}
                aria-label={block.alt}
                onTimeUpdate={handleVideoTimeUpdate}
              />
            )}
          </div>

          {showStaticPosterOnly && (
            <div className="animation-controls">
              <button
                type="button"
                className="animation-play-btn"
                onClick={() => setAllowReducedMotionVideo(true)}
              >
                Reproduzir animação
              </button>
              <span
                style={{
                  fontSize: '0.82rem',
                  color: 'var(--muted)',
                }}
              >
                Movimento reduzido ativo: exibindo quadro estático inicial.
              </span>
            </div>
          )}
        </>
      );
    }

    return (
      <div
        className="animation-stage animation-stage--react"
        role="region"
        aria-label={block.alt}
      >
        <WidgetHost
          widgetId={block.component}
          props={block.props}
          extraProps={
            block.steps && block.steps.length > 0
              ? { activeStepIndex }
              : undefined
          }
          fallbackLabel={block.alt}
        />
      </div>
    );
  };

  return (
    <figure id={block.id} className="block-animation">
      <div className="animation-header">
        <div className="animation-title">
          <InlineRenderer text={block.title} context={context} />
        </div>
      </div>

      {renderStage()}

      {steps && steps.length > 0 && (
        <>
          <div
            className="animation-steps"
            role="group"
            aria-label="Marcadores de cena da animação"
          >
            {steps.map((step, idx) => {
              const isActive = idx === activeStepIndex;
              return (
                <button
                  key={idx}
                  type="button"
                  className={
                    isActive
                      ? 'animation-step-btn is-active'
                      : 'animation-step-btn'
                  }
                  aria-current={isActive ? 'step' : undefined}
                  onClick={() => {
                    if (block.engine === 'manim_video') {
                      const timeS =
                        typeof step.time_s === 'number' ? step.time_s : 0;
                      handleManimStepClick(idx, timeS);
                    } else {
                      setActiveStepIndex(idx);
                    }
                  }}
                >
                  {typeof step.time_s === 'number' && (
                    <span className="animation-step-time">
                      {formatTimeSeconds(step.time_s)}
                    </span>
                  )}
                  <span>
                    <InlineRenderer text={step.label} context={context} />
                  </span>
                </button>
              );
            })}
          </div>

          {activeStep && (
            <div className="animation-step-note" aria-live="polite">
              <InlineRenderer text={activeStep.note} context={context} />
            </div>
          )}
        </>
      )}

      <figcaption className="animation-caption">
        <InlineRenderer text={block.caption} context={context} />
      </figcaption>
    </figure>
  );
}
