// Copyright (c) 2026, The Emergent Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package deepvision

import (
	"os"
	"path/filepath"
	"slices"
	"testing"

	"cogentcore.org/core/base/fsx"
	"github.com/emer/axon/v2/axon"
	"github.com/emer/axon/v2/sims/deepvision/obj3dsac"
	"github.com/emer/emergent/v2/egui"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestSynFail checks that each Test trial has new synaptic failures
// (Com.PFail), at the expected rate, with no change in the learned weights,
// and that there are none for PFail = 0, even if some were left from before.
// It needs the images and morphs, and a GPU, as for [TestMorphs].
func TestSynFail(t *testing.T) {
	if testing.Short() {
		t.Skip("long test")
	}
	base := PathParams["Base"]
	orig := *base
	defer func() { *base = orig }()
	pfail := float32(0)
	*base = append(slices.Clone(orig), &axon.PathSel{Sel: "Path", Doc: "TestSynFail",
		Set: func(pt *axon.PathParams) {
			pt.Com.PFail = pfail
			pt.Com.PFailSWt.SetBool(true)
		}})
	cfg, _ := egui.NewConfig[Config]()
	cfg.GUI = false
	cfg.GPU = true
	cfg.Run.V2Plus, cfg.Run.V3Plus, cfg.Run.DP, cfg.Run.V4Plus = true, true, true, true
	cfg.Run.TEOPlus, cfg.Run.TE = true, true
	cfg.Env.MorphShuffles = 0
	cfg.Run.NData = 2
	cfg.Env.TestMorphs = true
	ss := &Sim{}
	ss.SetConfig(cfg)
	if !fsx.Exists(filepath.Join(ss.MorphsDir(), MorphsIndexFile)) {
		t.Skip("morphs not found at:", ss.MorphsDir())
	}
	defer axon.GPURelease()
	ss.ConfigSim()
	wd, _ := os.Getwd()
	require.NoError(t, os.Chdir(t.TempDir())) // for the saved files
	defer os.Chdir(wd)
	ss.Morphs.Indexes = []int{0, 1}
	ss.UpdateMorphRows()
	ss.Envs.ByMode(Test).(*obj3dsac.Env).Render.ObjFiles = ss.MorphFiles()
	ss.ConfigLoops()

	nsyn := int(ss.Net.NetIxs().NSyns)
	state := func() (lwt []float32, fail []bool, nfail int) {
		axon.RunSynFailResetSyn(0) // a run is needed for the sync
		axon.RunDoneSynapses()
		for i := range nsyn {
			lwt = append(lwt, axon.Synapses.Value2D(i, int(axon.LWt)))
			f := axon.Synapses.Value2D(i, int(axon.Wt)) == 0
			fail = append(fail, f)
			if f {
				nfail++
			}
		}
		return
	}
	var fails [][]bool
	var nfails []int
	ss.Loops.Loop(Test, Trial).OnStart.Add("TestSynFail", func() {
		_, f, n := state()
		fails = append(fails, f)
		nfails = append(nfails, n)
	})

	pfail = 0.1
	ss.Init()
	lwt0, _, n0 := state()
	ss.TestAll()
	lwt1, _, _ := state()
	assert.True(t, slices.Equal(lwt0, lwt1), "learned weights changed")
	expect := 0.0
	for i := range nsyn {
		pti := axon.SynapseIxs.Value2D(i, int(axon.SynPathIndex))
		expect += float64(ss.Net.Paths[pti].Params.Com.WtFailP(axon.Synapses.Value2D(i, int(axon.SWt))))
	}
	require.Greater(t, len(fails), 4)
	t.Log("synapses:", nsyn, "zero at start:", n0, "expected failures:", int(expect), "failed on each trial:", nfails)
	for i := range fails {
		assert.InEpsilon(t, expect, float64(nfails[i]-n0), 0.1)
		if i > 0 {
			assert.False(t, slices.Equal(fails[i-1], fails[i]), "same failures on trials %d and %d", i-1, i)
		}
	}

	// the last failures are there at the start of this test
	fails, nfails = nil, nil
	pfail = 0
	ss.ApplyParams()
	axon.ToGPUParams()
	_, _, left := state()
	assert.Greater(t, left, n0)
	ss.TestAll()
	for _, n := range nfails {
		assert.Equal(t, n0, n)
	}
}
