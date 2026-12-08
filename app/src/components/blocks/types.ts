import type { BookProfile, EpistemicMode, ReferenceItem } from '../../schema';

export interface BlockRenderContext {
  bookSlug: string;
  docId: string;
  profile: BookProfile;
  epistemicMode?: EpistemicMode;
  proofsDefaultOpen?: boolean;
  isPracticeDoc?: boolean;
  references: Record<string, ReferenceItem>;
  resolveAssetUrl: (relPath: string) => string;
  resolveInternalLink: (href: string) => string;
  calloutLabels?: Record<string, string>;
  formulaLabels?: Record<string, string>;
  suppressIds?: boolean;
}
