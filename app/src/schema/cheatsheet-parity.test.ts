import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import { z } from 'zod';
import {
  BlockSchema,
  EpistemicModeSchema,
  ExerciseArchetypeSchema,
  SubBlockSchema,
} from './blocks';

function extractBlockType(schema: z.ZodTypeAny): string {
  let current: z.ZodTypeAny = schema;
  while (current instanceof z.ZodEffects) {
    current = current.innerType();
  }
  if (current instanceof z.ZodDiscriminatedUnion) {
    const types = new Set(
      (current.options as z.ZodTypeAny[]).map(extractBlockType),
    );
    if (types.size !== 1) {
      throw new Error(`Discriminated union com tipos mistos: ${[...types]}`);
    }
    return [...types][0]!;
  }
  if (current instanceof z.ZodObject) {
    const typeField = current.shape.type;
    if (typeField instanceof z.ZodLiteral && typeof typeField.value === 'string') {
      return typeField.value;
    }
  }
  throw new Error(`Não foi possível extrair discriminante "type" do schema.`);
}

const cheatsheetPath = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  '../../../.agents/skills/chapter-author/references/blocks-cheatsheet.md',
);
const cheatsheet = readFileSync(cheatsheetPath, 'utf8');

describe('Paridade entre Zod (blocks.ts) e blocks-cheatsheet.md', () => {
  it('mantém paridade exata 1:1 entre BlockSchema.options e cabeçalhos ### `<type>`', () => {
    const zodBlocks = BlockSchema.options.map(extractBlockType).sort();
    const docBlocks = [...cheatsheet.matchAll(/^### `([a-z_]+)`\s*$/gm)]
      .map((m) => m[1]!)
      .sort();

    expect(docBlocks).toEqual(zodBlocks);
  });

  it('documenta exatamente os 9 tipos de SubBlockSchema.options na whitelist de SubBlock', () => {
    const zodSubBlocks = SubBlockSchema.options.map(extractBlockType).sort();
    const sectionMatch = cheatsheet.match(
      /## Whitelist de `SubBlock`[\s\S]*?exclusivamente estes \d+ tipos\*\*:\s*\n([^\n]+)/,
    );
    expect(sectionMatch).not.toBeNull();

    const docSubBlocks = [...sectionMatch![1]!.matchAll(/`([a-z_]+)`/g)]
      .map((m) => m[1]!)
      .sort();

    expect(docSubBlocks).toEqual(zodSubBlocks);
    expect(zodSubBlocks).toHaveLength(9);
  });

  it('documenta todos os 6 valores de EpistemicModeSchema.options', () => {
    const zodModes = [...EpistemicModeSchema.options].sort();
    expect(zodModes).toHaveLength(6);

    const bookMetaMatch = cheatsheet.match(/`epistemic_mode\?`\s*\(`([^`]+)`\)/);
    expect(bookMetaMatch).not.toBeNull();
    const docModes = bookMetaMatch![1]!.split('|').map((s) => s.trim()).sort();
    expect(docModes).toEqual(zodModes);

    const overrideMatch = cheatsheet.match(
      /`epistemic_mode_override\?`\s*\(`([^`]+)`\)/,
    );
    expect(overrideMatch).not.toBeNull();
    const docOverrideModes = overrideMatch![1]!
      .split('|')
      .map((s) => s.trim())
      .filter((s) => s !== 'null')
      .sort();
    expect(docOverrideModes).toEqual(zodModes);
  });

  it('documenta todos os 6 valores de ExerciseArchetypeSchema.options', () => {
    const zodArchetypes = [...ExerciseArchetypeSchema.options].sort();
    expect(zodArchetypes).toHaveLength(6);

    const archetypeMatch = cheatsheet.match(/`archetype\?`\s*\(`([^`]+)`\)/);
    expect(archetypeMatch).not.toBeNull();

    const docArchetypes = [...archetypeMatch![1]!.matchAll(/"([a-z_]+)"/g)]
      .map((m) => m[1]!)
      .sort();
    expect(docArchetypes).toEqual(zodArchetypes);
  });
});
