import { describe, expect, it } from 'vitest';
import {
  CONTEXT_WINDOW_128K,
  CONTEXT_WINDOW_32K,
  DEFAULT_VIDEO_TOKEN_BUDGET_PROPS,
  PRISMA_8B_KV_MIB_PER_TOKEN,
  VIDEO_TOKEN_BUDGET_PRESETS,
  computeVideoTokenBudget,
  videoTokenBudgetLabPropsSchema,
  videoTokenBudgetLabWidget,
} from './video-token-budget-lab';

describe('video-token-budget-lab widget contract & math', () => {
  it('validates defaultProps and presets while rejecting invalid payloads', () => {
    expect(videoTokenBudgetLabWidget.id).toBe('video-token-budget-lab');
    expect(videoTokenBudgetLabWidget.bookSlug).toBe('visao-linguagem-vlms');
    expect(videoTokenBudgetLabWidget.kind).toBe('interactive_lab');

    const parsedEmpty = videoTokenBudgetLabPropsSchema.safeParse({});
    expect(parsedEmpty.success).toBe(true);
    if (parsedEmpty.success) {
      expect(parsedEmpty.data).toEqual(DEFAULT_VIDEO_TOKEN_BUDGET_PROPS);
    }

    for (const preset of VIDEO_TOKEN_BUDGET_PRESETS) {
      expect(videoTokenBudgetLabPropsSchema.safeParse(preset.params).success).toBe(true);
    }

    expect(videoTokenBudgetLabPropsSchema.safeParse({ durationSec: 5 }).success).toBe(false);
    expect(videoTokenBudgetLabPropsSchema.safeParse({ durationSec: 700 }).success).toBe(false);
    expect(videoTokenBudgetLabPropsSchema.safeParse({ fps: 0.1 }).success).toBe(false);
    expect(videoTokenBudgetLabPropsSchema.safeParse({ fps: 8.0 }).success).toBe(false);
    expect(videoTokenBudgetLabPropsSchema.safeParse({ tokensPerFrame: 32 }).success).toBe(false);
    expect(videoTokenBudgetLabPropsSchema.safeParse({ tokensPerFrame: 1024 }).success).toBe(false);
    expect(videoTokenBudgetLabPropsSchema.safeParse({ temporalPool: 3 }).success).toBe(false);
    expect(videoTokenBudgetLabPropsSchema.safeParse({ extraField: 'x' }).success).toBe(false);
  });

  it('computes exact frame sampling, temporal pooling, token count and Prisma-8B KV cache', () => {
    // Preset 1: 60s @ 1 FPS, 256 tok/frame, pool 2× -> 60 frames -> 30 effective -> 7.680 tokens -> 0,9375 GiB
    const p1 = computeVideoTokenBudget(VIDEO_TOKEN_BUDGET_PRESETS[0].params);
    expect(p1.frames).toBe(60);
    expect(p1.effectiveFrames).toBe(30);
    expect(p1.totalVisualTokens).toBe(7680);
    expect(p1.window32kRatio).toBeCloseTo(7680 / CONTEXT_WINDOW_32K, 10);
    expect(p1.kvCacheGib).toBeCloseTo((7680 * PRISMA_8B_KV_MIB_PER_TOKEN) / 1024, 10);
    expect(p1.exceeds32k).toBe(false);
    expect(p1.exceeds128k).toBe(false);

    // Preset 2: 600s @ 0.5 FPS, 256 tok/frame, pool 4× -> 300 frames -> 75 effective -> 19.200 tokens -> 2,34375 GiB
    const p2 = computeVideoTokenBudget(VIDEO_TOKEN_BUDGET_PRESETS[1].params);
    expect(p2.frames).toBe(300);
    expect(p2.effectiveFrames).toBe(75);
    expect(p2.totalVisualTokens).toBe(19200);
    expect(p2.kvCacheGib).toBeCloseTo(2.34375, 10);
    expect(p2.exceeds32k).toBe(false);
    expect(p2.comparisons[0].exceeds32k).toBe(true); // 1× = 76.800 > 32k

    // Preset 3: 120s @ 4 FPS, 256 tok/frame, pool 1× -> 480 frames -> 122.880 tokens -> 15,00 GiB
    const p3 = computeVideoTokenBudget(VIDEO_TOKEN_BUDGET_PRESETS[2].params);
    expect(p3.frames).toBe(480);
    expect(p3.effectiveFrames).toBe(480);
    expect(p3.totalVisualTokens).toBe(122880);
    expect(p3.kvCacheGib).toBeCloseTo(15.0, 10);
    expect(p3.exceeds32k).toBe(true);
    expect(p3.exceeds128k).toBe(false);
  });

  it('enforces ceiling rounding for odd frames and monotonicity across temporalPool factors', () => {
    const odd = computeVideoTokenBudget({
      durationSec: 10,
      fps: 0.7,
      tokensPerFrame: 128,
      temporalPool: 4,
    });
    expect(odd.frames).toBe(7);
    expect(odd.effectiveFrames).toBe(2); // ceil(7 / 4)
    expect(odd.totalVisualTokens).toBe(256);

    const [c1, c2, c4] = odd.comparisons;
    expect(c1.totalVisualTokens).toBeGreaterThanOrEqual(c2.totalVisualTokens);
    expect(c2.totalVisualTokens).toBeGreaterThanOrEqual(c4.totalVisualTokens);
    expect(odd.window128kRatio).toBeCloseTo(odd.totalVisualTokens / CONTEXT_WINDOW_128K, 10);
  });
});
