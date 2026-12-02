import type { BookProfile, ReferenceItem } from '../../schema';

export interface BlockRenderContext {
  bookSlug: string;
  docId: string;
  profile: BookProfile;
  references: Record<string, ReferenceItem>;
  resolveAssetUrl: (relPath: string) => string;
  resolveInternalLink: (href: string) => string;
  calloutLabels?: Record<string, string>;
  formulaLabels?: Record<string, string>;
}
