import './widgets.css';

export {
  clamp,
  formatIntPt,
  formatPctPt,
  formatPt,
  formatSignedPt,
  type FormatPctOptions,
} from './format';

export {
  CHART_COLORS,
  CHART_DASH_PATTERNS,
  SVG_TOKENS,
  chartColor,
  chartDash,
  type ChartColorToken,
} from './svg-tokens';

export {
  LabShell,
  useSyncedProps,
  type LabPresetItem,
  type LabShellProps,
} from './LabShell';

export {
  ControlsGrid,
  ParamSlider,
  type ControlsGridProps,
  type ParamSliderProps,
} from './ParamSlider';

export {
  KpiCard,
  KpiStrip,
  type KpiCardProps,
  type KpiStripProps,
  type KpiTone,
} from './KpiStrip';

export {
  SvgPlotFrame,
  VizPanel,
  type PlotMargin,
  type SvgPlotContext,
  type SvgPlotFrameProps,
  type VizPanelProps,
} from './VizPanel';

export {
  RegimeBanner,
  type RegimeBannerProps,
  type RegimeTone,
} from './RegimeBanner';
