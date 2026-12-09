from analyzer.core.analysis_modules import AnalyzerModule
from analyzer.core.columns import Column
from attrs import define
import awkward as ak
from typing import Optional


@define
class T_Xbb(AnalyzerModule):
    """
    Computes the mass-decorrelated GlobalParT-3 X->bb discriminator score:
    D = sig / (sig + bkg)
    """

    input_col: Column
    qcd_col: Column = Column("globalParT3_QCD")
    sig_col: Column = Column("globalParT3_Xbb")

    def run(self, columns, params):
        jets = columns[self.input_col]

        sig = jets[self.sig_col]
        bkg = jets[self.qcd_col]

        denom = sig + bkg

        disc = ak.where(denom > 0, sig / denom, 0.0)

        columns[self.input_col + Column("T_Xbb")] = disc

        return columns, []

    def inputs(self, metadata):
        return [self.input_col]

    def outputs(self, metadata):
        return [self.input_col + Column("T_Xbb")]


@define
class RegressedMass(AnalyzerModule):
    """
    m_regressed = massCorrGeneric * mass * (1 - rawFactor)
    """

    input_col: Column
    corr_col: Column = Column("globalParT3_massCorrGeneric")
    mass_col: Column = Column("mass")
    raw_factor_col: Column = Column("rawFactor")

    def run(self, columns, params):
        jets = columns[self.input_col]

        corr = jets[self.corr_col]
        mass = jets[self.mass_col]
        raw_factor = jets[self.raw_factor_col]

        reg_mass = corr * mass * (1.0 - raw_factor)
        columns[self.input_col + Column("massRegressed")] = reg_mass

        return columns, []

    def inputs(self, metadata):
        return [self.input_col]

    def outputs(self, metadata):
        return [self.input_col + Column("massRegressed")]


@define
class T_HVV(AnalyzerModule):
    """
    Computes GlobalParT-3 H->VV discriminant score:
    T_HVV = (P_HVV4q + P_HVV3q) / (P_QCD + P_Top + P_HVV4q + P_HVV3q)
    """

    input_col: Column

    def run(self, columns, params):
        fatjets = columns[self.input_col]

        p_top = (
            fatjets.globalParT3_TopbWev
            + fatjets.globalParT3_TopbWmv
            + fatjets.globalParT3_TopbWq
            + fatjets.globalParT3_TopbWqq
            + fatjets.globalParT3_TopbWtauhv
        )

        num = fatjets.globalParT3_XWW4q + fatjets.globalParT3_XWW3q

        den = fatjets.globalParT3_QCD + p_top + num

        thvv = ak.where(den > 0, num / den, 0.0)

        columns[self.input_col + Column("globalParT3_Top")] = p_top
        columns[self.input_col + Column("T_HVV")] = thvv

        return columns, []

    def inputs(self, metadata):
        return [self.input_col]

    def outputs(self, metadata):
        return [
            self.input_col + Column("T_HVV"),
            self.input_col + Column("globalParT3_Top"),
        ]


@define
class HHKinematicVarsMaker(AnalyzerModule):
    """
    Computes di-fatjet (HH = bb + VV) kinematics and ratios for BDT input:
    - m_jj: Invariant mass of (bb + VV)
    - pt_jj: Transverse momentum of (bb + VV)
    - dPhi_jj: |dPhi(bb, VV)|
    - ratio_ptVV_ptbb: pt(VV) / pt(bb)
    - ratio_ptVV_ptjj: pt(VV) / pt(jj)
    """

    bb_col: Column
    vv_col: Column
    output_col: Column

    def run(self, columns, params):
        bb_jets = columns[self.bb_col]
        vv_jets = columns[self.vv_col]

        # Extract 1D record per event (returns None for events with 0 candidates)
        bb = ak.firsts(bb_jets)
        vv = ak.firsts(vv_jets)

        # Di-fatjet 4-vector sum
        hh = bb + vv

        # Compute scalar quantities (these contain None for empty events)
        m_jj = hh.mass
        pt_jj = hh.pt
        dphi_jj = abs(bb.delta_phi(vv))

        bb_pt = bb.pt
        vv_pt = vv.pt

        # Safe denominators prevent divide-by-zero RuntimeWarnings
        safe_bb_pt = ak.where((bb_pt > 0) & (~ak.is_none(bb_pt)), bb_pt, 1.0)
        safe_pt_jj = ak.where((pt_jj > 0) & (~ak.is_none(pt_jj)), pt_jj, 1.0)

        ratio_ptVV_ptbb = ak.where(
            (bb_pt > 0) & (~ak.is_none(bb_pt)), vv_pt / safe_bb_pt, 0.0
        )
        ratio_ptVV_ptjj = ak.where(
            (pt_jj > 0) & (~ak.is_none(pt_jj)), vv_pt / safe_pt_jj, 0.0
        )

        # Convert option arrays (None) to var-length collections ([]) using ak.singletons
        # so HistogramBuilder can flatten them naturally
        columns[self.output_col] = ak.zip(
            {
                "m_jj": ak.singletons(m_jj),
                "pt_jj": ak.singletons(pt_jj),
                "dPhi_jj": ak.singletons(dphi_jj),
                "ratio_ptVV_ptbb": ak.singletons(ratio_ptVV_ptbb),
                "ratio_ptVV_ptjj": ak.singletons(ratio_ptVV_ptjj),
            }
        )

        return columns, []

    def inputs(self, metadata):
        return [self.bb_col, self.vv_col]

    def outputs(self, metadata):
        return [self.output_col]


@define
class AddJetIdxField(AnalyzerModule):
    """
    Adds a new field to the input jet collection that contains the index of each jet in the original collection.
    This is useful for linking jets to other collections (e.g., PFCandidates) after selections have been applied:

    jet_col: The input jet collection to which the index field (jetIdx) will be added.
    """

    jet_col: Column

    def run(self, columns, params):
        jets = columns[self.jet_col]
        jet_idx = ak.local_index(jets)
        columns[self.jet_col + Column("jetIdx")] = jet_idx
        return columns, []

    def inputs(self, metadata):
        return [self.jet_col]

    def outputs(self, metadata):
        return [self.jet_col + Column("jetIdx")]


@define
class FatJetPFCandidateSelector(AnalyzerModule):
    """
    Selects PFCandidates associated with the selected fat jets and creates a
    new collection of PFCandidates that are linked to the selected fat jets:

    fatjet_col: The input fat jet collection.
    link_col: The input collection that links fat jets to PFCandidates (e.g., FatJetPFCand).
    pfcand_col: The input PFCandidate collection.
    output_col: The output collection of PFCandidates associated with the selected fat jets.
    """

    fatjet_col: Column
    link_col: Column
    pfcand_col: Column
    output_col: Column

    def run(self, columns, params):
        fat_jets = columns[self.fatjet_col]
        pf_candidates = columns[self.pfcand_col]

        links = columns[self.link_col]
        mine = links[
            links.jetIdx == fat_jets.jetIdx
        ]  # the (jetIdx, pfCandIdx) rows of this jet
        pf = pf_candidates[mine.pfCandIdx]
        columns[self.output_col] = pf
        return columns, []

    def inputs(self, metadata):
        return [self.fatjet_col, self.pfcand_col, self.link_col]

    def outputs(self, metadata):
        return [self.output_col]
