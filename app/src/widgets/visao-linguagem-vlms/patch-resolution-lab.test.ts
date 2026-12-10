import { describe, expect, it } from 'vitest';
import {
  BASE_REF_TOKENS,
  DEFAULT_PATCH_RESOLUTION_PROPS,
  MAX_ANYRES_HIGH_RES_TILES,
  PATCH_RESOLUTION_PRESETS,
  PRISMA_8B_KV_BYTES_PER_TOKEN,
  computePatchBudget,
  patchResolutionLabPropsSchema,
  patchResolutionLabWidget,
} from './patch-resolution-lab';

describe('patch-resolution-lab widget contract & math', () => {
  it('validates defaultProps and valid payloads while rejecting invalid inputs', () => {
    expect(patchResolutionLabWidget.id).toBe('patch-resolution-lab');
    expect(patchResolutionLabWidget.bookSlug).toBe('visao-linguagem-vlms');
    expect(patchResolutionLabWidget.kind).toBe('interactive_lab');

    const parsedDefault = patchResolutionLabPropsSchema.safeParse(DEFAULT_PATCH_RESOLUTION_PROPS);
    expect(parsedDefault.success).toBe(true);

    const parsedEmpty = patchResolutionLabPropsSchema.safeParse({});
    expect(parsedEmpty.success).toBe(true);
    if (parsedEmpty.success) {
      expect(parsedEmpty.data).toEqual(DEFAULT_PATCH_RESOLUTION_PROPS);
    }

    // Rejeita dimensões fora da faixa, patchSize inválido, modo desconhecido e chaves extras
    expect(patchResolutionLabPropsSchema.safeParse({ width: 128 }).success).toBe(false);
    expect(patchResolutionLabPropsSchema.safeParse({ height: 4096 }).success).toBe(false);
    expect(patchResolutionLabPropsSchema.safeParse({ patchSize: 32 }).success).toBe(false);
    expect(patchResolutionLabPropsSchema.safeParse({ mode: 'crop' }).success).toBe(false);
    expect(patchResolutionLabPropsSchema.safeParse({ unknownProp: 1 }).success).toBe(false);
  });

  it('computes exact resize 336x336 baseline and KV cache bytes for Prisma-8B', () => {
    expect(PRISMA_8B_KV_BYTES_PER_TOKEN).toBe(131_072);

    const ref = computePatchBudget({
      width: 336,
      height: 336,
      patchSize: 14,
      mode: 'resize',
      merge2x2: false,
    });

    expect(ref.gridW).toBe(24);
    expect(ref.gridH).toBe(24);
    expect(ref.tiles).toBe(1);
    expect(ref.rawPatches).toBe(BASE_REF_TOKENS);
    expect(ref.tokensAfterConnector).toBe(576);
    expect(ref.relativeAttentionCost).toBeCloseTo(1.0, 10);
    expect(ref.aspectDistortion).toBeCloseTo(1.0, 10);
    expect(ref.kvCacheMiB).toBeCloseTo(72.0, 10); // 576 * 0.125 MiB

    // Com fusão espacial 2×2: tokens caem 4× e atenção quadrática cai 16×
    const merged = computePatchBudget({
      width: 336,
      height: 336,
      patchSize: 14,
      mode: 'resize',
      merge2x2: true,
    });
    expect(merged.tokensAfterConnector).toBe(144);
    expect(merged.relativeAttentionCost).toBeCloseTo(1 / 16, 10);
    expect(merged.kvCacheMiB).toBeCloseTo(18.0, 10);
  });

  it('enforces AnyRes tile cap (+1 global thumbnail) and aspect preservation on presets', () => {
    for (const preset of PATCH_RESOLUTION_PRESETS) {
      const res = computePatchBudget({
        width: preset.width,
        height: preset.height,
        patchSize: 14,
        mode: 'anyres',
        merge2x2: true,
      });

      expect(res.highResTiles).toBeGreaterThanOrEqual(1);
      expect(res.highResTiles).toBeLessThanOrEqual(MAX_ANYRES_HIGH_RES_TILES);
      expect(res.tiles).toBe(res.highResTiles + 1);
      expect(res.hasThumbnail).toBe(true);
      expect(res.rawPatches).toBe(res.tiles * 576);
      expect(res.tokensAfterConnector).toBe(res.rawPatches / 4);
      expect(res.aspectDistortion).toBeGreaterThanOrEqual(1);
    }

    // Documento A4 (1024x1440) deve preservar orientação retrato (rows > cols)
    const docAnyRes = computePatchBudget({
      width: 1024,
      height: 1440,
      patchSize: 14,
      mode: 'anyres',
      merge2x2: true,
    });
    expect(docAnyRes.tileRows).toBeGreaterThan(docAnyRes.tileCols);
    expect(docAnyRes.tiles).toBe(7);
    expect(docAnyRes.tokensAfterConnector).toBe(1008);

    // Tela panorâmica (1920x1080) deve preservar orientação paisagem (cols > rows)
    const screenAnyRes = computePatchBudget({
      width: 1920,
      height: 1080,
      patchSize: 14,
      mode: 'anyres',
      merge2x2: true,
    });
    expect(screenAnyRes.tileCols).toBeGreaterThan(screenAnyRes.tileRows);
    expect(screenAnyRes.tiles).toBe(9);
    expect(screenAnyRes.tokensAfterConnector).toBe(1296);

    // Foto padrão (672x448): 2x1 + 1 = 3 tiles -> 432 tokens fundidos
    const photoAnyRes = computePatchBudget({
      width: 672,
      height: 448,
      patchSize: 14,
      mode: 'anyres',
      merge2x2: true,
    });
    expect(photoAnyRes.tiles).toBe(3);
    expect(photoAnyRes.tokensAfterConnector).toBe(432);
  });

  it('guarantees even per-tile patch grids for P=16 with merge2x2 (20x20 -> 100 tok/tile)', () => {
    const resizeP16 = computePatchBudget({
      width: 1024,
      height: 1440,
      patchSize: 16,
      mode: 'resize',
      merge2x2: true,
    });
    expect(resizeP16.tileSidePx).toBe(320);
    expect(resizeP16.patchesPerTileSide).toBe(20);
    expect(resizeP16.patchesPerTileSide % 2).toBe(0);
    expect(resizeP16.rawPatches).toBe(400);
    expect(resizeP16.tokensPerTile).toBe(100);
    expect(resizeP16.tokensAfterConnector).toBe(100);

    // Documento A4 em AnyRes com P=16 e merge2x2: 7 tiles × 100 = 700 tokens exatos
    const docAnyResP16 = computePatchBudget({
      width: 1024,
      height: 1440,
      patchSize: 16,
      mode: 'anyres',
      merge2x2: true,
    });
    expect(docAnyResP16.tileSidePx).toBe(320);
    expect(docAnyResP16.patchesPerTileSide).toBe(20);
    expect(docAnyResP16.tiles).toBe(7);
    expect(docAnyResP16.rawPatches).toBe(2800);
    expect(docAnyResP16.tokensPerTile).toBe(100);
    expect(docAnyResP16.tokensAfterConnector).toBe(700);
  });

  it('rounds native resolution to even multiples of 2*P, computes real aspect distortion and preserves preset counts', () => {
    const nativePhoto = computePatchBudget({
      width: 672,
      height: 448,
      patchSize: 14,
      mode: 'native',
      merge2x2: true,
    });
    const nativeDoc = computePatchBudget({
      width: 1024,
      height: 1440,
      patchSize: 14,
      mode: 'native',
      merge2x2: true,
    });
    const nativeScreen = computePatchBudget({
      width: 1920,
      height: 1080,
      patchSize: 14,
      mode: 'native',
      merge2x2: true,
    });

    // Foto padrão (672x448) já é múltipla exata de 2P=28 -> 384 tokens e distorção exata 1.0
    expect(nativePhoto.gridW % 2).toBe(0);
    expect(nativePhoto.gridH % 2).toBe(0);
    expect(nativePhoto.aspectDistortion).toBeCloseTo(1.0, 10);
    expect(nativePhoto.tiles).toBe(1);
    expect(nativePhoto.tokensAfterConnector).toBe(384);

    // Documento A4 (1024x1440) -> 1036x1428 -> 1887 tokens e distorção real ~1.02022x
    expect(nativeDoc.effectiveWidth).toBe(1036);
    expect(nativeDoc.effectiveHeight).toBe(1428);
    expect(nativeDoc.gridW).toBe(74);
    expect(nativeDoc.gridH).toBe(102);
    expect(nativeDoc.tokensAfterConnector).toBe(1887);
    expect(nativeDoc.aspectDistortion).toBeCloseTo((1036 / 1428) / (1024 / 1440), 10);
    expect(nativeDoc.aspectDistortion).toBeCloseTo(1.02022, 4);

    // Tela panorâmica (1920x1080) -> 1932x1092 -> 2691 tokens e distorção real ~1.00483x
    expect(nativeScreen.effectiveWidth).toBe(1932);
    expect(nativeScreen.effectiveHeight).toBe(1092);
    expect(nativeScreen.gridW % 2).toBe(0);
    expect(nativeScreen.gridH % 2).toBe(0);
    expect(nativeScreen.tokensAfterConnector).toBe(2691);
    expect(nativeScreen.aspectDistortion).toBeCloseTo((1920 / 1080) / (1932 / 1092), 10);
    expect(nativeScreen.tokensAfterConnector).toBeGreaterThan(nativePhoto.tokensAfterConnector);
    expect(nativeScreen.kvCacheMiB).toBeGreaterThan(nativePhoto.kvCacheMiB);
  });

  it('reduces raw patch count when switching from P=14 to P=16 across all modes', () => {
    for (const mode of ['resize', 'anyres', 'native'] as const) {
      const p14 = computePatchBudget({
        width: 1024,
        height: 672,
        patchSize: 14,
        mode,
        merge2x2: false,
      });
      const p16 = computePatchBudget({
        width: 1024,
        height: 672,
        patchSize: 16,
        mode,
        merge2x2: false,
      });
      expect(p16.rawPatches).toBeLessThan(p14.rawPatches);
    }
  });
});
