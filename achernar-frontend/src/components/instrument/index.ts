/*
 * The instrument kit (redesign plan 7.2): domain components on top of the
 * shadcn primitives. M2 ships the ones that need no live data.
 */

export { StatusGlyph, type StatusGlyphProps } from "./StatusGlyph";
export { StatusChip, type StatusChipProps, type StatusChipVariant } from "./StatusChip";
export { NoData } from "./NoData";
export { Readout, type ReadoutProps, type ReadoutSize, type ReadoutProgress } from "./Readout";
export { effectiveReadoutState, type ReadoutState } from "./readoutModel";
export { KeyValueList, type KeyValueListProps, type KeyValueRow } from "./KeyValueList";
export { Pane, PanelHeader, type PaneProps, type PanelHeaderProps } from "./Pane";
export { Toolbar, type ToolbarItem, type ToolbarProps } from "./Toolbar";
export { NumberField, type NumberFieldProps } from "./NumberField";
export { PlannedNotice, type PlannedNoticeProps } from "./PlannedNotice";
export { TimeSeries, type TimeSeriesProps } from "./TimeSeries";
export { staticSource, type SeriesSpec, type TimeSeriesData, type TimeSeriesSource, type VizSlot } from "./timeSeriesModel";
export { WorkspaceBoundary, PaneBoundary, type BoundaryProps } from "./Boundary";
export { CapabilityGate, type CapabilityGateProps, type CapabilityPredicate, type GateState } from "./CapabilityGate";
export { CommandStatusChip, type CommandStatusChipProps } from "./CommandStatusChip";
export {
  CommandButton,
  ConfirmResendDialog,
  type CommandButtonProps,
  type CommandRunOptions,
  type ConfirmResendDialogProps,
} from "./CommandButton";
export { ControlField, type ControlFieldProps } from "./ControlField";
export { inFlightRecord, latestRecord } from "./commandRecordModel";
export {
  controlFieldKind,
  controlLabel,
  controlPrecision,
  controlStep,
  controlUnit,
  controlValueText,
  humanize,
  isNumericKind,
  type ControlFieldKind,
} from "./controlFieldModel";
