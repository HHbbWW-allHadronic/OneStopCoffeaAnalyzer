from __future__ import annotations

import functools as ft
from typing import Literal
import itertools as it
from .style import StyleSet
from analyzer.utils.structure_tools import (
    ItemWithMeta,
    commonDict,
    dictToDot,
    dotFormat,
)
from .processors import BasePostprocessor
from .plots.plots_1d import (
    plotOne,
    plotRatio,
    plotRatioOfRatios,
    plotModel,
    plotEfficiency,
    plotCDF,
)
from .plots.plots_2d import plot2D, plotRatio2D
from attrs import define, field

ResultSet = list[list[ItemWithMeta]]


@define
class Histogram1D(BasePostprocessor):
    output_name: str
    style_set: str | StyleSet = field(factory=StyleSet)
    scale: Literal["log", "linear"] = "linear"
    normalize: bool = False
    show_stacked_unc: bool = True
    show_info: bool = False

    def getRunFuncs(self, group, prefix=None):
        if isinstance(group, dict):
            unstacked = group["unstacked"]
            stacked = group["stacked"]
        else:
            unstacked = group
            stacked = None
        common_meta = commonDict(it.chain((stacked or []), (unstacked or [])))
        output_path = dotFormat(
            self.output_name, **dict(dictToDot(common_meta)), prefix=prefix
        )
        pc = self.plot_configuration.makeFormatted(common_meta)
        yield ft.partial(
            plotOne,
            unstacked,
            stacked,
            common_meta,
            output_path,
            scale=self.scale,
            style_set=self.style_set,
            normalize=self.normalize,
            show_info=self.show_info,
            plot_configuration=pc,
            show_stacked_unc=self.show_stacked_unc,
        )


@define
class RatioPlot(BasePostprocessor):
    output_name: str
    scale: Literal["log", "linear"] = "linear"
    normalize: bool = False
    ratio_ylim: tuple[float, float] | None = (0, 2)
    ratio_hlines: list[float] = field(factory=lambda: [1.0])
    ratio_height: float = 0.5
    ratio_type: Literal["poisson", "poisson-ratio", "efficiency", "significance"] = (
        "poisson"
    )
    no_stack: bool = False
    show_den_unc: bool = True
    show_den_unc_ratio: bool = True

    def getRunFuncs(self, group, prefix=None):
        numerator = group["numerator"]
        denominator = group["denominator"]
        common_meta = commonDict(it.chain(numerator, denominator))
        output_path = dotFormat(
            self.output_name, prefix=prefix, **dict(dictToDot(common_meta))
        )
        pc = self.plot_configuration.makeFormatted(common_meta)
        yield ft.partial(
            plotRatio,
            denominator,
            numerator,
            output_path,
            self.style_set,
            normalize=self.normalize,
            ratio_ylim=self.ratio_ylim,
            ratio_type=self.ratio_type,
            scale=self.scale,
            ratio_hlines=self.ratio_hlines,
            ratio_height=self.ratio_height,
            no_stack=self.no_stack,
            show_den_unc=self.show_den_unc,
            plot_configuration=pc,
            show_den_unc_ratio=self.show_den_unc_ratio,
        )


@define
class EfficiencyPlot(BasePostprocessor):
    output_name: str
    scale: Literal["log", "linear"] = "linear"
    normalize: bool = False
    ratio_ylim: tuple[float, float] = (0, 1.05)  # Set default efficiency axis range
    ratio_hlines: list[float] = field(
        factory=lambda: []
    )  # No dashed line at 1.0 by default
    ratio_height: float = 0.5
    ratio_type: Literal["poisson", "poisson-ratio", "efficiency", "significance"] = (
        "efficiency"
    )
    no_stack: bool = False

    def getRunFuncs(self, group, prefix=None):
        numerator = group["numerator"]
        denominator = group["denominator"]
        common_meta = commonDict(it.chain(numerator, denominator))
        output_path = dotFormat(
            self.output_name, prefix=prefix, **dict(dictToDot(common_meta))
        )
        pc = self.plot_configuration.makeFormatted(common_meta)
        yield ft.partial(
            plotEfficiency,
            denominator,
            numerator,
            output_path,
            self.style_set,
            normalize=self.normalize,
            ratio_ylim=self.ratio_ylim,
            ratio_type=self.ratio_type,
            scale=self.scale,
            ratio_hlines=self.ratio_hlines,
            ratio_height=self.ratio_height,
            no_stack=self.no_stack,
            plot_configuration=pc,
        )


@define
class RatioOfRatiosPlot(BasePostprocessor):
    output_name: str
    r1_label: str = "{numerator.dataset_title}/{denominator.dataset_title}"
    r2_label: str = "{numerator.dataset_title}/{denominator.dataset_title}"
    double_ratio_label: str = "Double Ratio"
    scale: Literal["log", "linear"] = "linear"
    normalize: bool = False
    ratio_ylim: tuple[float, float] | None = (0, 2)
    ratio_hlines: list[float] = field(factory=lambda: [1.0])
    ratio_height: float = 0.5
    ratio_type: Literal["poisson", "poisson-ratio", "efficiency", "significance"] = (
        "poisson"
    )

    def getRunFuncs(self, group, prefix=None):
        num_group = group["numerator"]
        den_group = group["denominator"]

        # Ensure we have exactly one item per component
        if len(num_group["numerator"]) != 1:
            raise ValueError(
                f"Expected exactly 1 item for num_group['numerator'], got {len(num_group['numerator'])}"
            )
        if len(num_group["denominator"]) != 1:
            raise ValueError(
                f"Expected exactly 1 item for num_group['denominator'], got {len(num_group['denominator'])}"
            )
        if len(den_group["numerator"]) != 1:
            raise ValueError(
                f"Expected exactly 1 item for den_group['numerator'], got {len(den_group['numerator'])}"
            )
        if len(den_group["denominator"]) != 1:
            raise ValueError(
                f"Expected exactly 1 item for den_group['denominator'], got {len(den_group['denominator'])}"
            )

        num_numerator = num_group["numerator"][0]
        num_denominator = num_group["denominator"][0]
        den_numerator = den_group["numerator"][0]
        den_denominator = den_group["denominator"][0]

        common_meta = commonDict(
            [num_numerator, num_denominator, den_numerator, den_denominator]
        )

        r1_meta = commonDict([num_numerator, num_denominator])
        r2_meta = commonDict([den_numerator, den_denominator])

        r1_label = dotFormat(self.r1_label, **dict(dictToDot(r1_meta)))
        r2_label = dotFormat(self.r2_label, **dict(dictToDot(r2_meta)))

        output_path = dotFormat(
            self.output_name, prefix=prefix, **dict(dictToDot(common_meta))
        )
        pc = self.plot_configuration.makeFormatted(common_meta)
        yield ft.partial(
            plotRatioOfRatios,
            num_numerator,
            num_denominator,
            den_numerator,
            den_denominator,
            output_path,
            self.style_set,
            r1_label=r1_label,
            r2_label=r2_label,
            double_ratio_label=self.double_ratio_label,
            normalize=self.normalize,
            ratio_ylim=self.ratio_ylim,
            ratio_type=self.ratio_type,
            scale=self.scale,
            ratio_hlines=self.ratio_hlines,
            ratio_height=self.ratio_height,
            plot_configuration=pc,
        )


@define
class Histogram2D(BasePostprocessor):
    output_name: str
    scale: Literal["log", "linear"] = "linear"
    normalize: bool = False
    vline: float | None = None
    hline: float | None = None

    def getRunFuncs(self, group, prefix=None):
        if len(group) != 1:
            raise RuntimeError()
        hist = group[0]
        common_meta = commonDict(group)
        output_path = dotFormat(
            self.output_name, prefix=prefix, **dict(dictToDot(common_meta))
        )
        pc = self.plot_configuration.makeFormatted(common_meta)
        yield ft.partial(
            plot2D,
            hist,
            common_meta,
            output_path,
            style_set=self.style_set,
            normalize=self.normalize,
            plot_configuration=pc,
            color_scale=self.scale,
            vline=self.vline,
            hline=self.hline,
        )


@define
class ModelPlot(BasePostprocessor):
    output_name: str
    scale: Literal["log", "linear"] = "linear"
    normalize: bool = False
    ratio_ylim: tuple[float, float] = (0, 2)
    ratio_hlines: list[float] = field(factory=lambda: [1.0])
    ratio_height: float = 0.5
    ratio_type: Literal["poisson", "poisson-ratio", "efficiency", "significance"] = (
        "poisson"
    )

    def getRunFuncs(self, group, prefix=None):
        data = group.get("data", [])
        backgrounds = group.get("background", [])
        signals = group.get("signal", []) or group.get("signals", [])

        items = list(it.chain(data, backgrounds, signals))
        if not items:
            return

        if len(data) != 1:
            raise RuntimeError(f"Expected 1 data histogram, got {len(data)}")
        data = data[0]

        if not backgrounds:
            raise RuntimeError("Expected at least 1 background histogram")

        if len(signals) != 1:
            raise RuntimeError(f"Expected 1 signal histogram, got {len(signals)}")
        signal = signals[0]

        common_meta = commonDict(items)
        output_path = dotFormat(
            self.output_name, prefix=prefix, **dict(dictToDot(common_meta))
        )
        pc = self.plot_configuration.makeFormatted(common_meta)

        yield ft.partial(
            plotModel,
            data,
            backgrounds,
            signal,
            output_path,
            self.style_set,
            normalize=self.normalize,
            ratio_ylim=self.ratio_ylim,
            ratio_type=self.ratio_type,
            scale=self.scale,
            ratio_hlines=self.ratio_hlines,
            ratio_height=self.ratio_height,
            plot_configuration=pc,
        )


@define
class RatioPlot2D(BasePostprocessor):
    output_name: str
    scale: Literal["log", "linear"] = "linear"
    normalize: bool = False
    ratio_type: Literal["poisson", "poisson-ratio", "efficiency", "significance"] = (
        "poisson"
    )
    z_range: tuple[float, float] | None = None
    center: float | str | None = "auto"
    cmap: str | None = None
    cbar_title: str | None = None
    mask_zeros: bool = False
    vline: float | None = None
    hline: float | None = None

    def getRunFuncs(self, group, prefix=None):
        numerators = group["numerator"]
        denominator = group["denominator"]
        if not denominator:
            raise RuntimeError("Expected at least 1 denominator histogram")

        # One figure per numerator
        for num in numerators:
            common_meta = commonDict(it.chain([num], denominator))
            output_path = dotFormat(
                self.output_name, prefix=prefix, **dict(dictToDot(common_meta))
            )
            pc = self.plot_configuration.makeFormatted(common_meta)
            yield ft.partial(
                plotRatio2D,
                denominator,
                [num],
                common_meta,
                output_path,
                style_set=self.style_set,
                ratio_type=self.ratio_type,
                normalize=self.normalize,
                plot_configuration=pc,
                color_scale=self.scale,
                z_range=self.z_range,
                center=self.center,
                cmap=self.cmap,
                cbar_title=self.cbar_title,
                mask_zeros=self.mask_zeros,
                vline=self.vline,
                hline=self.hline,
            )


@define
class CDFPlot(BasePostprocessor):
    """Cumulative distribution of a 1D histogram.

    ``direction="below"`` gives the fraction a cut at x would remove (i.e. the
    generation skipped); ``"above"`` gives the fraction that survives.

    Example::

        CDFPlot(
            output_name="cdf_{histogram_name}",
            cut_markers=[50, 100, 150, 200, 250, 300],
            dump_table=True,
        )
    """

    output_name: str
    style_set: str | StyleSet = field(factory=StyleSet)

    direction: Literal["below", "above"] = "below"
    draw: Literal["markers", "steps"] = "markers"
    scale: Literal["log", "linear"] = "linear"
    include_flow: bool = True
    as_percent: bool = False
    show_unc: bool = False

    cut_markers: list[float] = field(factory=list)
    annotate_cuts: bool = True
    hlines: list[float] = field(factory=list)
    ylim: tuple[float, float] | None = None

    show_yields: bool = False
    dump_table: bool = False

    def getRunFuncs(self, group, prefix=None):
        if isinstance(group, dict):
            items = list(
                it.chain(
                    group.get("unstacked") or [],
                    group.get("stacked") or [],
                    group.get("numerator") or [],
                    group.get("denominator") or [],
                )
            )
        else:
            items = list(group)

        items = [i for i in items if i is not None]
        if not items:
            return

        common_meta = commonDict(items)
        output_path = dotFormat(
            self.output_name, prefix=prefix, **dict(dictToDot(common_meta))
        )
        pc = self.plot_configuration.makeFormatted(common_meta)

        yield ft.partial(
            plotCDF,
            items,
            common_meta,
            output_path,
            self.style_set,
            direction=self.direction,
            draw=self.draw,
            include_flow=self.include_flow,
            as_percent=self.as_percent,
            scale=self.scale,
            show_unc=self.show_unc,
            cut_markers=tuple(self.cut_markers),
            annotate_cuts=self.annotate_cuts,
            hlines=tuple(self.hlines),
            ylim=self.ylim,
            show_yields=self.show_yields,
            dump_table=self.dump_table,
            plot_configuration=pc,
        )
