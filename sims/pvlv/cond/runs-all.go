// Copyright (c) 2023, The Emergent Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package cond

import "sort"

var RunNames []string

func init() {
	RunNames = make([]string, len(AllRuns))
	idx := 0
	for nm := range AllRuns {
		RunNames[idx] = nm
		idx++
	}
	sort.Strings(RunNames)
}

var AllRuns = map[string]*Run{
	"PosAcq_A100": {
		Doc:   "Standard positive valence acquisition: A = 100%",
		Cond1: "PosAcq_A100",
	},
	"PosExt_A0": {
		Doc:   "extinguish positive valence: A_NR_Pos -- typically use after some amount of PosAcq_A100",
		Cond1: "PosExt_A0",
	},
	"PosAcqExt_A100Wts": {
		Doc:     "Load weights of acquisition A 100%, go directly to extinguish -- must save weights from PosAcq_A100 first",
		Weights: "PosAcq_A100",
		Cond1:   "PosExt_A0",
	},
	"PosAcqExt_A100_A0": {
		Doc:   "Standard positive valence acquisition: A = 100%, then extinction A0",
		Cond1: "PosAcq_A100",
		Cond2: "PosExt_A0",
	},
	"PosAcq_A100B50": {
		Doc:   "Standard positive valence acquisition: A = 100%, B = 50%",
		Cond1: "PosAcq_A100B50",
	},
	"PosAcq_A100B0": {
		Doc:   "Standard positive valence acquisition: A = 100%, B = 0%",
		Cond1: "PosAcq_A100B0",
	},
	"PosExt_A0B0": {
		Doc:   "extinguish positive valence: A_NR_Pos, B_NR_Pos",
		Cond1: "PosExt_A0B0",
	},
	"PosAcq_A50": {
		Doc:   "A = 50%",
		Cond1: "PosAcq_A50",
	},
	"PosAcq_ACycle100_50_0_Blk10": {
		Doc:   "A transitions: 100%, 50%, 0%, 50%, 100% for 10 blocks each",
		Cond1: "PosAcq_A100",
		Cond2: "PosAcq_A50_Blk10",
		Cond3: "PosExt_A0_Blk10",
		Cond4: "PosAcq_A50_Blk10",
		Cond5: "PosAcq_A100_Blk10",
	},
	"PosAcq_ACycle100_50_0_Blk20": {
		Doc:   "A transitions: 100%, 50%, 0%, 50%, 100% for 20 blocks each",
		Cond1: "PosAcq_A100",
		Cond2: "PosAcq_A50_Blk20",
		Cond3: "PosExt_A0_Blk20",
		Cond4: "PosAcq_A50_Blk20",
		Cond5: "PosAcq_A100_Blk20",
	},
	"PosAcqExt_A100B50_A0B0": {
		Doc:   "positive valence acquisition A=100%, B=50%, then extinguish A, B = 0%",
		Cond1: "PosAcq_A100B50",
		Cond2: "PosExt_A0B0",
	},
	"PosAcqExt_A100B50_Wts": {
		Doc:     "Load weights of acquisition A = 100%, B = 50%, go directly to extinguish -- must save weights from PosAcq_A100B50",
		Weights: "PosAcq_A100B50",
		Cond1:   "PosExt_A0B0",
	},
	"PosAcqExtAcq_A100B50_A0B0_A100B50": {
		Doc:   "Full cycle: acq, ext, acq, A=100%, B=50%, then extinguish, then acq again, marked as ReAcq",
		Cond1: "PosAcq_A100B50",
		Cond2: "PosExt_A0B0",
		Cond3: "PosReAcq_A100B50",
	},
	"PosAcqExtAcq_A100_A0_A100": {
		Doc:   "Full cycle: acq, ext, acq, A=100%, then extinguish, then acq again, marked as ReAcq",
		Cond1: "PosAcq_A100",
		Cond2: "PosExt_A0",
		Cond3: "PosReAcq_A100",
	},
	"PosAcqExt_A100B100": {
		Doc:   "",
		Cond1: "PosAcq_A100B100",
		Cond2: "PosExt_A0B0",
	},
	"PosAcq_A100B25": {
		Doc:   "",
		Cond1: "PosAcq_A100B25",
	},
	"NegAcq_D100": {
		Doc:   "",
		Cond1: "NegAcq_D100",
	},
	"NegAcq_D100E25": {
		Doc:   "",
		Cond1: "NegAcq_D100E25",
	},
	"NegAcqMag": {
		Doc:   "",
		Cond1: "NegAcqMag",
	},
	"PosAcqMag": {
		Doc:   "",
		Cond1: "PosAcqMag",
	},
	"NegAcqExt_D100": {
		Doc:   "",
		Cond1: "NegAcq_D100",
		Cond2: "NegExt_D0",
	},
	"NegExt_D0": {
		Doc:   "",
		Cond1: "NegExt_D0",
	},
	"NegExt_D100Wts": {
		Doc:     "Load weights of negative acquisition D 100%, go directly to extinguish -- must save weights from NegAcq_D100 first",
		Weights: "NegAcq_D100",
		Cond1:   "NegExt_D0",
	},
	"NegAcqExt_D100E25": {
		Doc:   "",
		Cond1: "NegAcq_D100E25",
		Cond2: "NegExt_D0E0",
	},
	"NegExt_D0E0": {
		Doc:   "",
		Cond1: "NegExt_D0E0",
	},
	"PosCondInhib": {
		Doc:   "",
		Cond1: "PosAcq_cxA",
		Cond2: "PosCondInhib",
		Cond3: "PosCondInhib_test",
	},
	"PosSecondOrderCond": {
		Doc:   "",
		Cond1: "PosAcqPreSecondOrder",
		Cond2: "PosSecondOrderCond",
	},
	"PosBlocking": {
		Doc:   "",
		Cond1: "PosBlocking_A_train",
		Cond2: "PosBlocking",
		Cond3: "PosBlocking_test",
	},
	"PosBlocking2": {
		Doc:   "",
		Cond1: "PosBlocking_A_train",
		Cond2: "PosBlocking",
		Cond3: "PosBlocking2_test",
	},
	"NegCondInhib": {
		Doc:   "",
		Cond1: "NegAcq_D100E25",
		Cond2: "NegCondInh",
		Cond3: "NegCondInh_test",
	},
	"AbaRenewal": {
		Doc:   "",
		Cond1: "PosAcq_cxA",
		Cond2: "PosExtinct_cxB",
		Cond3: "PosRenewal_cxA",
	},
	"NegBlocking": {
		Doc:   "",
		Cond1: "NegBlocking_E_train",
		Cond2: "NegBlocking",
		Cond3: "NegBlocking_test",
	},
	"PosSum_test": {
		Doc:   "",
		Cond1: "PosSumAcq",
		Cond2: "PosSumCondInhib",
		Cond3: "PosSum_test",
	},
	"NegSum_test": {
		Doc:   "",
		Cond1: "NegSumAcq",
		Cond2: "NegSumCondInhib",
		Cond3: "NegSum_test",
	},
	"UnblockingValue": {
		Doc:   "",
		Cond1: "Unblocking_train",
		Cond2: "UnblockingValue",
		Cond3: "UnblockingValue_test",
	},
	"UnblockingIdentity": {
		Doc:   "",
		Cond1: "Unblocking_trainUS",
		Cond2: "UnblockingIdentity",
		Cond3: "UnblockingIdentity_test",
	},
	"Overexpect": {
		Doc:   "",
		Cond1: "Overexpect_train",
		Cond2: "OverexpectCompound",
		Cond3: "Overexpect_test",
	},
	"PosMagChange": {
		Doc:   "",
		Cond1: "PosAcqMag",
		Cond2: "PosAcqMagChange",
		Cond3: "Overexpect_test",
	},
	"NegMagChange": {
		Doc:   "",
		Cond1: "NegAcqMag",
		Cond2: "NegAcqMagChange",
	},
	"PosNeg": {
		Doc:   "",
		Cond1: "PosOrNegAcq",
	},
	"PosAcqEarlyUSTest": {
		Doc:   "",
		Cond1: "PosAcq_A100B50",
		Cond2: "PosAcqEarlyUS_test",
	},
	"PosOrNegAcq": {
		Doc:   "",
		Cond1: "PosOrNegAcq",
	},
	"PosCondInhib_test": {
		Doc:   "For debugging",
		Cond1: "PosCondInhib_test",
	},
	"US0": {
		Doc:   "",
		Cond1: "US0",
	},
}
