// Copyright (c) 2026, The Emergent Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package deepvision

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"cogentcore.org/core/base/fsx"
	"github.com/emer/axon/v2/axon"
	"github.com/emer/axon/v2/sims/deepvision/obj3dsac"
	"github.com/emer/emergent/v2/egui"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestMorphs runs a Test epoch on 4 morphs, with no trained
// weights, to check that the morph env and stats run. It needs
// the images and morphs in $SIM_DATA/images (see README.md), and a GPU.
func TestMorphs(t *testing.T) {
	if testing.Short() {
		t.Skip("long test")
	}
	cfg, _ := egui.NewConfig[Config]()
	cfg.GUI = false
	cfg.GPU = true
	cfg.Run.V2Plus, cfg.Run.V3Plus, cfg.Run.DP, cfg.Run.V4Plus = true, true, true, true
	cfg.Run.TEOPlus, cfg.Run.TE = true, true
	cfg.Run.NData = 2
	cfg.Env.TestMorphs = true
	cfg.Env.MorphsDir = "$SIM_DATA/images/CU3D_morphs" // all of the morphs
	cfg.Env.MorphShuffles = 0
	ss := &Sim{}
	ss.SetConfig(cfg)
	if !fsx.Exists(filepath.Join(ss.MorphsDir(), MorphsIndexFile)) {
		t.Skip("morphs not found at:", ss.MorphsDir())
	}
	defer axon.GPURelease()
	ss.ConfigSim() // the Train env opens its images relative to the current dir
	dir := t.TempDir()
	wd, _ := os.Getwd()
	require.NoError(t, os.Chdir(dir)) // for the saved files
	defer os.Chdir(wd)
	require.NotNil(t, ss.Morphs)
	assert.Equal(t, 950, ss.Morphs.NumRows())
	ev := ss.Envs.ByMode(Test).(*obj3dsac.Env)
	nobjs := len(ss.morphObjFiles)
	if nobjs == 0 {
		t.Skip("original objects not found at:", ss.Config.Env.ObjsDir)
	}
	assert.Equal(t, 92, nobjs)
	assert.Equal(t, nobjs+950, len(ev.Render.ObjFiles))
	assert.Equal(t, (nobjs+950)/2*8*2, ss.MorphTestTrials())
	for _, fn := range ss.morphObjFiles {
		assert.True(t, fsx.Exists(filepath.Join(ss.MorphsDir(), fn)), fn)
	}

	// just 4 morphs, of 2 pairs, and their 3 objects: 4 trajectories of
	// 8 ticks with NData = 2, where the last one repeats the first object
	ss.Morphs.Indexes = []int{0, 1, 5, 6}
	ss.UpdateMorphRows()
	ev.Render.ObjFiles = ss.MorphFiles()
	ss.ConfigLoops()
	assert.Equal(t, 64, ss.MorphTestTrials())
	ss.Init()
	ss.TestAll()

	mdir := ss.Stats.Dir("Test").Dir("Morphs")
	ts := mdir.Float64("T")
	assert.Equal(t, 32, ts.Len()) // 16 steps x 2 data
	objs := map[string]bool{}
	for i := range ts.Len() {
		objs[mdir.StringValue("Obj").String1D(i)] = true
	}
	assert.Len(t, objs, 4)
	trial := ss.Stats.Dir("Test").Dir("Trial") // as plotted
	assert.Equal(t, 64, trial.StringValue("TrialName").Len())
	for _, nm := range morphTrialStats([]string{"TE", "TEO"}) {
		tsr := trial.Float64(morphTrialName(nm))
		require.Equal(t, 64, tsr.Len(), nm)
		var vals []float64 // of the morphs
		for i := range tsr.Len() {
			if v := tsr.Float1D(i); !math.IsNaN(trial.Float64("MorphT").Float1D(i)) {
				vals = append(vals, v)
			} else if strings.HasSuffix(nm, "_State") {
				assert.GreaterOrEqual(t, v, -1.0) // also for the objects
			} else if strings.HasSuffix(nm, "_PrevState") {
				continue // below
			} else {
				assert.True(t, math.IsNaN(v), nm)
			}
		}
		assert.Equal(t, fmt.Sprint(mdir.Float64(nm).Values), fmt.Sprint(vals), nm) // can be NaN
	}
	for _, lnm := range []string{"TE", "TEO"} { // for the same data index
		st, prev := trial.Float64(lnm+"_State"), trial.Float64(lnm+"_PrevState")
		for i := range prev.Len() {
			if i < 16 {
				assert.True(t, math.IsNaN(prev.Float1D(i)))
			} else {
				assert.Equal(t, st.Float1D((i/16)*16-2+i%2), prev.Float1D(i))
			}
		}
	}
	for _, lnm := range []string{"TE", "TEO"} {
		ma := ss.morphAttrs[lnm]
		require.Len(t, ma.ObjStates, 3)
		for i := range ts.Len() {
			tick := mdir.Float64("Tick").Int1D(i)
			row := ss.morphRows[mdir.StringValue("Obj").String1D(i)]
			for _, ab := range []string{"A", "B"} {
				obj := ss.Morphs.Column(ab).StringRow(row, 0)
				require.Len(t, ma.ObjStates[obj], 8)
				assert.Equal(t, float64(ma.ObjStates[obj][tick]), mdir.Float64(lnm+"_State"+ab).Float1D(i))
			}
		}
		n, captured := 0, 0
		for _, v := range ma.N {
			n += v
		}
		for _, v := range trial.Float64(lnm + "_State").Values {
			if v >= 0 {
				captured++
			}
		}
		assert.Equal(t, captured, n)
		t.Log(ma)
	}
	curve := ss.Stats.Dir("Test").Dir("MorphCurve")
	assert.Equal(t, 2, curve.Float64("T").Len()) // .40 and .45
	rn := ss.RunName()
	assert.True(t, fsx.Exists(filepath.Join(dir, rn+"_morphs.tsv")))
	assert.True(t, fsx.Exists(filepath.Join(dir, rn+"_morphcurve.tsv")))
}

// TestMorphsMotion checks that TestNoRotate and TestNoMove turn off the
// rotation and movement of the morphs in the Test env. It needs the images
// and morphs, and a GPU, as for [TestMorphs].
func TestMorphsMotion(t *testing.T) {
	if testing.Short() {
		t.Skip("long test")
	}
	defer axon.GPURelease()
	axon.GPUInit()
	for _, noRot := range []bool{false, true} {
		for _, noMove := range []bool{false, true} {
			cfg, _ := egui.NewConfig[Config]()
			cfg.Run.NData = 2
			cfg.Env.TestMorphs = true
			cfg.Env.TestNoRotate, cfg.Env.TestNoMove = noRot, noMove
			ss := &Sim{}
			ss.SetConfig(cfg)
			if !fsx.Exists(filepath.Join(ss.MorphsDir(), MorphsIndexFile)) {
				t.Skip("morphs not found at:", ss.MorphsDir())
			}
			ss.ConfigEnv()
			ev := ss.Envs.ByMode(Test).(*obj3dsac.Env)
			ev.Init(0)
			ev.Step()
			tr := ev.Trial(0)
			rot, pos, img := tr.Obj.Rot, tr.Sac.ObjViewPos, tr.Image
			for range 7 {
				ev.Step()
			}
			assert.Equal(t, 7, ev.CurTick())
			assert.Equal(t, noRot, tr.Obj.Rot == rot)
			assert.Equal(t, noMove, tr.Sac.ObjViewPos == pos)
			assert.Equal(t, noRot && noMove, assert.ObjectsAreEqual(img, tr.Image))
		}
	}
}
