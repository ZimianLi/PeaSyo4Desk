import { useState } from "react";
import { useTranslation } from "next-i18next";
import {
  Button,
  Drawer,
  DrawerBody,
  DrawerContent,
  Radio,
  RadioGroup,
  Slider,
  Switch,
} from "@heroui/react";
import {
  PERFORMANCE_OPACITY_DEFAULT,
  PERFORMANCE_OPACITY_MAX,
  PERFORMANCE_OPACITY_MIN,
} from "../common/streamConstants";
import Ipc from "../lib/ipc";
import type {
  AssistButtonName,
  OnimushaAssistConfig,
  OnimushaAssistStatus,
} from "../lib/onimushaAssist";

const CONNECTED = "connected";

const KAKEI_BUTTON_OPTIONS: Array<{ value: AssistButtonName; label: string }> = [
  { value: "l1", label: "L1" },
  { value: "r1", label: "R1" },
  { value: "circle", label: "○" },
  { value: "cross", label: "×" },
  { value: "square", label: "□" },
  { value: "triangle", label: "△" },
];

const DODGE_BUTTON_OPTIONS: Array<{ value: AssistButtonName; label: string }> = [
  { value: "circle", label: "○" },
  { value: "cross", label: "×" },
  { value: "l1", label: "L1" },
  { value: "r1", label: "R1" },
];

type TouchpadPosition = "top" | "center" | "bottom";

type ActionBarProps = {
  type?: string;
  connectState?: string;
  audioMuted?: boolean;
  microphoneEnabled?: boolean;
  brightnessLabel?: string;
  fsrLabel?: string;
  disconnectAndStandby?: boolean;
  touchpadPosition?: TouchpadPosition;
  touchpadScale?: number;
  touchpadOpacity?: number;
  performanceOpacity?: number;
  onTogglePerformance?: () => void;
  onPressPs?: () => void;
  onLongPressPs?: () => void;
  onAudio?: () => void;
  onMicrophone?: () => void;
  onAdjustBrightness?: () => void;
  onAdjustFsr?: () => void;
  onDisconnect?: () => void;
  onDisconnectAndStandbyChange?: (enabled: boolean) => void;
  onTouchpadPositionChange?: (position: TouchpadPosition) => void;
  onTouchpadScaleChange?: (value: number | number[]) => void;
  onTouchpadOpacityChange?: (value: number | number[]) => void;
  onPerformanceOpacityChange?: (value: number | number[]) => void;
  onDrawerOpenChange?: (open: boolean) => void;
  onimushaAssistConfig?: OnimushaAssistConfig;
  onimushaAssistStatus?: OnimushaAssistStatus | null;
  onOnimushaAssistConfigChange?: (patch: Partial<OnimushaAssistConfig>) => void;
  onOnimushaAssistTestButton?: (button: AssistButtonName) => void;
};

function ActionBar(props: ActionBarProps) {
  const { t } = useTranslation("stream");
  const [drawerOpen, setDrawerOpen] = useState(false);

  const isConnected = props.connectState === CONNECTED;

  const setDrawerVisibility = (open: boolean) => {
    setDrawerOpen(open);
    props.onDrawerOpenChange?.(open);
  };

  const closeDrawer = () => {
    setDrawerVisibility(false);
  };

  const runAndClose = (callback?: () => void) => {
    closeDrawer();
    callback && callback();
  };

  const handleToggleFullscreen = () => {
    runAndClose(() => {
      Ipc.send("app", "toggleFullscreen");
    });
  };

  const normalizedTouchpadScale = Number.isFinite(Number(props.touchpadScale))
    ? Math.max(0.5, Math.min(2, Number(props.touchpadScale)))
    : 1;
  const normalizedTouchpadOpacity = Number.isFinite(Number(props.touchpadOpacity))
    ? Math.max(0, Math.min(0.8, Number(props.touchpadOpacity)))
    : 0.6;
  const normalizedPerformanceOpacity = Number.isFinite(Number(props.performanceOpacity))
    ? Math.max(
        PERFORMANCE_OPACITY_MIN,
        Math.min(PERFORMANCE_OPACITY_MAX, Number(props.performanceOpacity))
      )
    : PERFORMANCE_OPACITY_DEFAULT;
  const touchpadPosition = props.touchpadPosition || "center";

  return (
    <div id="actionBar">
      <Button
        variant="bordered"
        size="sm"
        style={{ color: "#fff" }}
        onPress={() => setDrawerVisibility(true)}
      >
        {t("Menu")}
      </Button>

      <Drawer isOpen={drawerOpen} onOpenChange={setDrawerVisibility} placement="right" size="xs">
        <DrawerContent className="h-[100dvh] max-h-[100dvh] overflow-hidden text-sm">
          <>
            <DrawerBody className="h-full min-h-0 overflow-hidden p-0">
              <div className="flex h-full min-h-0 flex-col">
                <div className="flex-1 min-h-0 overflow-y-auto overscroll-contain p-3">
                  <div className="flex flex-col gap-3 pb-3">
                    {isConnected && props.onTogglePerformance ? (
                      <Button
                        size="sm"
                        variant="flat"
                        className="justify-center"
                        onPress={() => runAndClose(props.onTogglePerformance)}
                      >
                        {t("Toggle Performance")}
                      </Button>
                    ) : null}

                    {isConnected && props.onPressPs ? (
                      <Button
                        size="sm"
                        variant="flat"
                        className="justify-center"
                        onPress={() => runAndClose(props.onPressPs)}
                      >
                        {t("Press PS Button")}
                      </Button>
                    ) : null}

                    {isConnected && props.type !== "cloud" && props.onLongPressPs ? (
                      <Button
                        size="sm"
                        variant="flat"
                        className="justify-center"
                        onPress={() => runAndClose(props.onLongPressPs)}
                      >
                        {t("Long press PS Button")}
                      </Button>
                    ) : null}

                    {isConnected && props.onAudio ? (
                      <Button
                        size="sm"
                        variant="flat"
                        className="justify-center"
                        onPress={() => runAndClose(props.onAudio)}
                      >
                        {props.audioMuted ? t("Open Audio") : t("Close Audio")}
                      </Button>
                    ) : null}

                    {isConnected && props.onMicrophone ? (
                      <Button
                        size="sm"
                        variant="flat"
                        className="justify-center"
                        onPress={() => runAndClose(props.onMicrophone)}
                      >
                        {props.microphoneEnabled ? t("Close Microphone") : t("Open Microphone")}
                      </Button>
                    ) : null}

                    {isConnected && props.onAdjustBrightness ? (
                      <Button
                        size="sm"
                        variant="flat"
                        className="justify-center"
                        onPress={() => runAndClose(props.onAdjustBrightness)}
                      >
                        {props.brightnessLabel || t("Brightness")}
                      </Button>
                    ) : null}

                    {isConnected && props.onAdjustFsr ? (
                      <Button
                        size="sm"
                        variant="flat"
                        className="justify-center"
                        onPress={() => runAndClose(props.onAdjustFsr)}
                      >
                        {props.fsrLabel || t("FSR")}
                      </Button>
                    ) : null}

                    <Button size="sm" variant="flat" className="justify-center" onPress={handleToggleFullscreen}>
                      {t("Toggle fullscreen")}
                    </Button>

                    {isConnected && props.onTouchpadPositionChange ? (
                      <div className="rounded-lg border border-default-200 p-3">
                        <RadioGroup
                          label={t("Touchpad position")}
                          orientation="horizontal"
                          size="sm"
                          value={touchpadPosition}
                          onValueChange={(value) =>
                            props.onTouchpadPositionChange &&
                            props.onTouchpadPositionChange(value as TouchpadPosition)
                          }
                        >
                          <Radio value="top">{t("Top")}</Radio>
                          <Radio value="center">{t("Center")}</Radio>
                          <Radio value="bottom">{t("Bottom")}</Radio>
                        </RadioGroup>
                      </div>
                    ) : null}

                    {isConnected && props.onTouchpadScaleChange ? (
                      <div className="rounded-lg border border-default-200 p-3">
                        <Slider
                          label={t("Touchpad size")}
                          size="sm"
                          step={0.05}
                          minValue={0.5}
                          maxValue={2}
                          value={normalizedTouchpadScale}
                          onChange={props.onTouchpadScaleChange}
                        />
                        <div className="mt-1 flex items-center justify-between text-xs text-default-400">
                          <span>0.5x</span>
                          <span>{normalizedTouchpadScale.toFixed(2)}x</span>
                          <span>2.0x</span>
                        </div>
                      </div>
                    ) : null}

                    {isConnected && props.onTouchpadOpacityChange ? (
                      <div className="rounded-lg border border-default-200 p-3">
                        <Slider
                          label={t("Touchpad opacity")}
                          size="sm"
                          step={0.05}
                          minValue={0}
                          maxValue={0.8}
                          value={normalizedTouchpadOpacity}
                          onChange={props.onTouchpadOpacityChange}
                        />
                        <div className="mt-1 flex items-center justify-between text-xs text-default-400">
                          <span>0.00</span>
                          <span>{normalizedTouchpadOpacity.toFixed(2)}</span>
                          <span>0.80</span>
                        </div>
                      </div>
                    ) : null}

                    {isConnected && props.onPerformanceOpacityChange ? (
                      <div className="rounded-lg border border-default-200 p-3">
                        <Slider
                          label={t("Performance opacity")}
                          size="sm"
                          step={0.05}
                          minValue={PERFORMANCE_OPACITY_MIN}
                          maxValue={PERFORMANCE_OPACITY_MAX}
                          value={normalizedPerformanceOpacity}
                          onChange={props.onPerformanceOpacityChange}
                        />
                        <div className="mt-1 flex items-center justify-between text-xs text-default-400">
                          <span>{PERFORMANCE_OPACITY_MIN.toFixed(2)}</span>
                          <span>{normalizedPerformanceOpacity.toFixed(2)}</span>
                          <span>{PERFORMANCE_OPACITY_MAX.toFixed(2)}</span>
                        </div>
                      </div>
                    ) : null}

                    {isConnected && props.onimushaAssistConfig && props.onOnimushaAssistConfigChange ? (
                      <div className="rounded-lg border border-default-200 p-3 flex flex-col gap-3">
                        <div className="flex items-center justify-between">
                          <span className="font-medium">{t("Onimusha Assist")}</span>
                          <Switch
                            size="sm"
                            isSelected={!!props.onimushaAssistConfig.enabled}
                            onValueChange={(enabled) =>
                              props.onOnimushaAssistConfigChange?.({ enabled })
                            }
                          />
                        </div>

                        {props.onimushaAssistConfig.enabled ? (
                          <div className="flex flex-col gap-3 text-xs">
                            <div className="flex items-center justify-between border-t border-default-100 pt-2">
                              <span className="text-default-500">{t("AI Model")}</span>
                              <span
                                className={
                                  props.onimushaAssistStatus?.modelLoaded
                                    ? "text-success font-medium"
                                    : "text-warning font-medium"
                                }
                              >
                                {props.onimushaAssistStatus?.modelLoaded
                                  ? t("Model Ready")
                                  : props.onimushaAssistStatus?.modelError || t("Model Loading")}
                              </span>
                            </div>

                            <div className="flex flex-col gap-1.5 border-t border-default-100 pt-2">
                              <div className="flex items-center justify-between">
                                <span>{t("AI Auto-Kakei")}</span>
                                <Switch
                                  size="sm"
                                  isSelected={!!props.onimushaAssistConfig.autoKakei}
                                  onValueChange={(autoKakei) =>
                                    props.onOnimushaAssistConfigChange?.({ autoKakei })
                                  }
                                />
                              </div>
                              <div className="flex flex-wrap gap-1">
                                {KAKEI_BUTTON_OPTIONS.map((opt) => (
                                  <Button
                                    key={`kakei-${opt.value}`}
                                    size="sm"
                                    className="h-6 min-w-8 px-1.5 text-xs"
                                    variant={
                                      props.onimushaAssistConfig?.kakeiButton === opt.value
                                        ? "solid"
                                        : "bordered"
                                    }
                                    color={
                                      props.onimushaAssistConfig?.kakeiButton === opt.value
                                        ? "secondary"
                                        : "default"
                                    }
                                    onPress={() =>
                                      props.onOnimushaAssistConfigChange?.({
                                        kakeiButton: opt.value,
                                      })
                                    }
                                  >
                                    {opt.label}
                                  </Button>
                                ))}
                              </div>
                            </div>

                            <div className="flex flex-col gap-1.5 border-t border-default-100 pt-2">
                              <div className="flex items-center justify-between">
                                <span>{t("Enable Auto-Issen")}</span>
                                <Switch
                                  size="sm"
                                  isSelected={!!props.onimushaAssistConfig.autoIssen}
                                  onValueChange={(autoIssen) =>
                                    props.onOnimushaAssistConfigChange?.({ autoIssen })
                                  }
                                />
                              </div>
                              <div className="text-[11px] text-default-400">
                                {t("Auto-Issen Hint")}
                              </div>
                              {props.onimushaAssistConfig.autoIssen ? (
                                <>
                                  <div className="flex flex-wrap gap-1">
                                    {KAKEI_BUTTON_OPTIONS.map((opt) => (
                                      <Button
                                        key={`issen-${opt.value}`}
                                        size="sm"
                                        className="h-6 min-w-8 px-1.5 text-xs"
                                        variant={
                                          props.onimushaAssistConfig?.issenButton === opt.value
                                            ? "solid"
                                            : "bordered"
                                        }
                                        color={
                                          props.onimushaAssistConfig?.issenButton === opt.value
                                            ? "warning"
                                            : "default"
                                        }
                                        onPress={() =>
                                          props.onOnimushaAssistConfigChange?.({
                                            issenButton: opt.value,
                                          })
                                        }
                                      >
                                        {opt.label}
                                      </Button>
                                    ))}
                                  </div>
                                  <Slider
                                    label={t("Issen Extra Delay (ms)")}
                                    size="sm"
                                    step={10}
                                    minValue={0}
                                    maxValue={150}
                                    value={props.onimushaAssistConfig.issenExtraDelayMs}
                                    onChange={(val) => {
                                      const raw = Array.isArray(val) ? Number(val[0]) : Number(val);
                                      if (Number.isFinite(raw)) {
                                        props.onOnimushaAssistConfigChange?.({
                                          issenExtraDelayMs: raw,
                                        });
                                      }
                                    }}
                                  />
                                  <div className="text-right text-[11px] text-default-400">
                                    {props.onimushaAssistConfig.issenExtraDelayMs} ms
                                  </div>
                                </>
                              ) : null}
                            </div>

                            <div className="flex flex-col gap-1.5 border-t border-default-100 pt-2">
                              <div className="flex items-center justify-between">
                                <span>{t("Blue Auto-Dodge (AI Gated)")}</span>
                                <Switch
                                  size="sm"
                                  isSelected={!!props.onimushaAssistConfig.autoBlueDodge}
                                  onValueChange={(autoBlueDodge) =>
                                    props.onOnimushaAssistConfigChange?.({ autoBlueDodge })
                                  }
                                />
                              </div>
                              {props.onimushaAssistConfig.autoBlueDodge ? (
                                <div className="flex flex-wrap gap-1">
                                  {DODGE_BUTTON_OPTIONS.map((opt) => (
                                    <Button
                                      key={`dodge-${opt.value}`}
                                      size="sm"
                                      className="h-6 min-w-8 px-1.5 text-xs"
                                      variant={
                                        props.onimushaAssistConfig?.dodgeButton === opt.value
                                          ? "solid"
                                          : "bordered"
                                      }
                                      color={
                                        props.onimushaAssistConfig?.dodgeButton === opt.value
                                          ? "primary"
                                          : "default"
                                      }
                                      onPress={() =>
                                        props.onOnimushaAssistConfigChange?.({
                                          dodgeButton: opt.value,
                                        })
                                      }
                                    >
                                      {opt.label}
                                    </Button>
                                  ))}
                                </div>
                              ) : null}
                            </div>

                            <div className="flex flex-col gap-1.5 border-t border-default-100 pt-2">
                              <Slider
                                label={t("Confidence Threshold")}
                                size="sm"
                                step={0.05}
                                minValue={0.35}
                                maxValue={0.95}
                                value={props.onimushaAssistConfig.threshold}
                                onChange={(val) => {
                                  const raw = Array.isArray(val) ? Number(val[0]) : Number(val);
                                  if (Number.isFinite(raw)) {
                                    props.onOnimushaAssistConfigChange?.({
                                      threshold: Math.round(raw * 100) / 100,
                                    });
                                  }
                                }}
                              />
                              <div className="text-right text-[11px] text-default-400">
                                {Math.round(props.onimushaAssistConfig.threshold * 100)}%
                              </div>

                              <Slider
                                label={t("Extra Delay (ms)")}
                                size="sm"
                                step={10}
                                minValue={0}
                                maxValue={200}
                                value={props.onimushaAssistConfig.triggerDelayMs}
                                onChange={(val) => {
                                  const raw = Array.isArray(val) ? Number(val[0]) : Number(val);
                                  if (Number.isFinite(raw)) {
                                    props.onOnimushaAssistConfigChange?.({ triggerDelayMs: raw });
                                  }
                                }}
                              />
                              <div className="text-right text-[11px] text-default-400">
                                {props.onimushaAssistConfig.triggerDelayMs} ms
                              </div>

                              <Slider
                                label={t("Pulse Duration (ms)")}
                                size="sm"
                                step={5}
                                minValue={25}
                                maxValue={150}
                                value={props.onimushaAssistConfig.pulseMs}
                                onChange={(val) => {
                                  const raw = Array.isArray(val) ? Number(val[0]) : Number(val);
                                  if (Number.isFinite(raw)) {
                                    props.onOnimushaAssistConfigChange?.({ pulseMs: raw });
                                  }
                                }}
                              />
                              <div className="text-right text-[11px] text-default-400">
                                {props.onimushaAssistConfig.pulseMs} ms
                              </div>

                              <div className="flex items-center justify-between pt-1">
                                <span>{t("Yield on Attack")}</span>
                                <Switch
                                  size="sm"
                                  isSelected={!!props.onimushaAssistConfig.yieldOnPlayerAttack}
                                  onValueChange={(yieldOnPlayerAttack) =>
                                    props.onOnimushaAssistConfigChange?.({ yieldOnPlayerAttack })
                                  }
                                />
                              </div>

                              <div className="flex items-center justify-between pt-1">
                                <span>{t("RTT/2 Compensation")}</span>
                                <Switch
                                  size="sm"
                                  isSelected={!!props.onimushaAssistConfig.rttCompensation}
                                  onValueChange={(rttCompensation) =>
                                    props.onOnimushaAssistConfigChange?.({ rttCompensation })
                                  }
                                />
                              </div>
                            </div>

                            {props.onOnimushaAssistTestButton ? (
                              <div className="flex gap-1.5 border-t border-default-100 pt-2">
                                <Button
                                  size="sm"
                                  variant="flat"
                                  color="secondary"
                                  className="flex-1 h-7 min-w-0 px-1 text-[11px]"
                                  onPress={() =>
                                    props.onOnimushaAssistTestButton?.(
                                      props.onimushaAssistConfig!.kakeiButton
                                    )
                                  }
                                >
                                  {t("Test Kakei Key")}
                                </Button>
                                <Button
                                  size="sm"
                                  variant="flat"
                                  color="warning"
                                  className="flex-1 h-7 min-w-0 px-1 text-[11px]"
                                  onPress={() =>
                                    props.onOnimushaAssistTestButton?.(
                                      props.onimushaAssistConfig!.issenButton
                                    )
                                  }
                                >
                                  {t("Test Issen Key")}
                                </Button>
                                <Button
                                  size="sm"
                                  variant="flat"
                                  color="primary"
                                  className="flex-1 h-7 min-w-0 px-1 text-[11px]"
                                  onPress={() =>
                                    props.onOnimushaAssistTestButton?.(
                                      props.onimushaAssistConfig!.dodgeButton
                                    )
                                  }
                                >
                                  {t("Test Dodge Key")}
                                </Button>
                              </div>
                            ) : null}

                            {props.onimushaAssistStatus ? (
                              <div className="rounded bg-default-100 p-2 font-mono text-[11px] leading-relaxed text-default-600">
                                <div>
                                  {t("Threat Label")}:{" "}
                                  {Math.round(props.onimushaAssistStatus.lastProb * 100)}% (
                                  {t("Peak Label")}{" "}
                                  {Math.round(props.onimushaAssistStatus.peakProb * 100)}%)
                                </div>
                                <div>
                                  {t("Pink Core")}: {props.onimushaAssistStatus.lastBrightPink} |{" "}
                                  {t("Blue Core")}: {props.onimushaAssistStatus.lastBrightBlue}
                                </div>
                                <div>
                                  {t("Kakei Short")}
                                  {props.onimushaAssistStatus.kakeiTriggers}/
                                  {t("Issen Short")}
                                  {props.onimushaAssistStatus.issenTriggers}/
                                  {t("Dodge Short")}
                                  {props.onimushaAssistStatus.dodgeTriggers} |{" "}
                                  {(props.onimushaAssistStatus.avgInferUs / 1000).toFixed(2)}ms
                                </div>
                              </div>
                            ) : null}
                          </div>
                        ) : null}
                      </div>
                    ) : null}

                  </div>
                </div>

                <div
                  className="shrink-0 border-t border-default-200 bg-content1 p-3"
                  style={{ paddingBottom: "calc(0.75rem + env(safe-area-inset-bottom))" }}
                >
                  <div className="flex flex-col gap-3">
                    {isConnected && props.onDisconnectAndStandbyChange ? (
                      <div className="rounded-lg border border-default-200 p-3">
                        <Switch
                          size="sm"
                          isSelected={!!props.disconnectAndStandby}
                          onValueChange={props.onDisconnectAndStandbyChange}
                        >
                          {t("Standby on disconnect")}
                        </Switch>
                      </div>
                    ) : null}

                    {props.onDisconnect ? (
                      <Button
                        size="sm"
                        color="danger"
                        className="justify-center"
                        onPress={() => runAndClose(props.onDisconnect)}
                      >
                        {t("Disconnect")}
                      </Button>
                    ) : null}
                  </div>
                </div>
              </div>
            </DrawerBody>
          </>
        </DrawerContent>
      </Drawer>
    </div>
  );
}

export default ActionBar;
