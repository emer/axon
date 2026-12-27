// Copyright (c) 2026, The Emergent Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package deepvision

import (
	"fmt"
	"math"
	"math/rand/v2"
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

// TestMorphs runs a Test epoch on 4 morphs, with no trained weights
// or prototypes, to check that the morph env and stats run. It needs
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
	// fake V1m prototypes for all categories, in 4 groups that share
	// a base pattern, which the clusters should recover.
	ly := ss.Net.LayerByName("V1m")
	protos := ss.Current.Dir(Train.String()).Dir("RSA").Dir("RAvgs").Dir("V1m")
	nu := ly.Shape.Len()
	bases := make([][]float64, 4)
	for g := range bases {
		bases[g] = make([]float64, nu)
		for i := range nu {
			bases[g][i] = rand.Float64()
		}
	}
	for ci, cat := range Objs {
		pt := protos.Float64(cat, ly.Shape.Sizes...)
		for i := range nu {
			pt.SetFloat1D(bases[ci%4][i]+0.2*rand.Float64(), i)
		}
	}
	ss.TestAll()

	mdir := ss.Stats.Dir("Test").Dir("Morphs")
	ts := mdir.Float64("T")
	assert.Equal(t, 32, ts.Len()) // 16 steps x 2 data
	objs := map[string]bool{}
	for i := range ts.Len() {
		objs[mdir.StringValue("Obj").String1D(i)] = true
	}
	assert.Len(t, objs, 4)
	pb := mdir.Float64("V1m_PropB")
	trial := ss.Stats.Dir("Test").Dir("Trial") // as plotted
	assert.Equal(t, trial.StringValue("TrialName").Len(), trial.Float64("V1m_PropB").Len())
	for _, nm := range morphTrialStats([]string{"TE", "V4", "V1m"}) {
		tsr := trial.Float64(morphTrialName(nm))
		require.Equal(t, 64, tsr.Len(), nm)
		var vals []float64 // of the morphs
		for i := range tsr.Len() {
			if v := tsr.Float1D(i); !math.IsNaN(trial.Float64("MorphT").Float1D(i)) {
				vals = append(vals, v)
			} else if strings.HasSuffix(nm, "_State") {
				assert.GreaterOrEqual(t, v, -1.0) // also for the objects
			} else {
				assert.True(t, math.IsNaN(v), nm)
			}
		}
		assert.Equal(t, fmt.Sprint(mdir.Float64(nm).Values), fmt.Sprint(vals), nm) // can be NaN
	}
	nvalid := 0
	for i := range pb.Len() {
		if p := pb.Float1D(i); !math.IsNaN(p) {
			assert.GreaterOrEqual(t, p, 0.0)
			assert.LessOrEqual(t, p, 1.0)
			nvalid++
		}
	}
	assert.Greater(t, nvalid, 0) // NaN if both correlations <= 0
	mc := ss.morphClusts["V1m"]
	require.NotNil(t, mc)
	assert.Equal(t, 4, mc.NClusters)
	for ci, cat := range Objs {
		assert.Equal(t, mc.CatCluster(Objs[ci%4]), mc.CatCluster(cat))
	}
	nchoice := 0
	for i := range ts.Len() {
		ch := 0.0
		for _, st := range []string{"ChoseA", "ChoseB", "ChoseOther"} {
			ch += mdir.Float64("V1m_" + st).Float1D(i)
		}
		if math.IsNaN(ch) {
			assert.Equal(t, 1.0, mdir.Float64("V1m_SameClust").Float1D(i))
			continue
		}
		nchoice++
		assert.Equal(t, 1.0, ch)
		mm := 0.0
		for _, st := range []string{"Major", "Minor", "Other"} {
			mm += mdir.Float64("V1m_" + st).Float1D(i)
		}
		assert.Equal(t, 1.0, mm) // T is never .5 here
	}
	t.Log("trials with different clusters:", nchoice)
	for _, lnm := range []string{"TE", "V4", "V1m"} {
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
	assert.True(t, fsx.Exists(filepath.Join(dir, rn+"_morphclusters.tsv")))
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
