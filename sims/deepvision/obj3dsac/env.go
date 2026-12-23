// Copyright (c) 2025, The Emergent Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// This file is a copy of github.com/emer/envs/v2/obj3dsac/env.go: sync changes manually.

package obj3dsac

import (
	"fmt"
	"image"

	"cogentcore.org/core/base/errors"
	"cogentcore.org/core/base/slicesx"
	"cogentcore.org/core/gpu"
	"cogentcore.org/core/math32"
	"cogentcore.org/core/xyz"
	"cogentcore.org/lab/base/randx"
	"cogentcore.org/lab/tensor"
	"github.com/emer/emergent/v2/env"
	"github.com/emer/emergent/v2/popcode"
	"github.com/emer/v1vision/v1std"
	"github.com/emer/v1vision/v1vision"
)

// TrialState has the state for one data-parallel trial of [Env].
type TrialState struct {

	// Obj is the object state.
	Obj ObjState

	// Sac is the saccade state.
	Sac Saccade

	// Image is the current rendered image.
	Image image.Image `display:"-"`
}

// Env renders 3D objects with saccadic eye movements live (using [Obj3DSac]),
// for NData trials in parallel, providing the same states as the
// obj3dsac_cached env, which presents saved renderings.
// All trials have the same trajectory length, so new objects are loaded
// for all trials at the same time.
type Env struct {

	// Name of this environment (Train, Test mode).
	Name string

	// NData is the number of trials to process in data-parallel.
	NData int

	// Render has the rendering parameters, the objects, and the scene.
	// Its Sac params are used for each trial.
	Render Obj3DSac

	// Trials has NData state per trial for last Step().
	Trials []TrialState

	// EyePop is the 2D population code for gaussian bump rendering
	// of eye position.
	EyePop popcode.TwoD

	// SacPop is the 2d population code for gaussian bump rendering
	// of saccade plan / execution.
	SacPop popcode.TwoD

	// ObjVelPop is the 2d population code for gaussian bump rendering
	// of object velocity.
	ObjVelPop popcode.TwoD

	// V1c has the full set of V1c complex and DoG color contrast filters.
	V1c v1std.V1cMulti

	// TrialCtr counts each object trajectory.
	TrialCtr env.Counter `display:"inline"`

	// Tick counts each step along the trajectory.
	Tick env.Counter `display:"inline"`

	// CurStates has the current rendered state tensors.
	CurStates map[string]*tensor.Float32

	// Rand is the random number generator for the env.
	// Created in Init if not already there.
	Rand randx.Rand `display:"-"`

	// RunRandSeed is the random seed multiplier for run counter.
	// It is set to 173 if 0 at start for consistent results by default.
	RunRandSeed int64 `edit:"-"`
}

func (ev *Env) Label() string { return ev.Name }

func (ev *Env) Trial(di int) *TrialState {
	return &ev.Trials[di]
}

func (ev *Env) Defaults() {
	ev.Render.Defaults()

	ev.EyePop.Defaults()
	ev.EyePop.Min.Set(-1.1, -1.1)
	ev.EyePop.Max.Set(1.1, 1.1)
	ev.EyePop.Sigma.Set(0.1, 0.1)

	ev.SacPop.Defaults()
	ev.SacPop.Min.Set(-0.45, -0.45)
	ev.SacPop.Max.Set(0.45, 0.45)

	ev.ObjVelPop.Defaults()
	ev.ObjVelPop.Min.Set(-0.45, -0.45)
	ev.ObjVelPop.Max.Set(0.45, 0.45)

	ev.V1c.Defaults()
	ev.V1c.SplitColor = false // false > true
	ev.V1c.StdLowMed16DegNoDoG()
}

// Config configures the env for given number of data parallel trials,
// using given GPU for the V1 filtering (can be nil).
// Opens the objects and makes the rendering scene.
func (ev *Env) Config(ndata int, netGPU *gpu.GPU) error {
	ev.NData = ndata
	v1vision.ComputeGPU = netGPU
	if ev.RunRandSeed == 0 {
		ev.RunRandSeed = 173
	}
	if ev.Rand == nil {
		randx.InitSysRand(&ev.Rand, ev.RunRandSeed)
	}
	ev.Render.Rand = ev.Rand
	if err := ev.Render.Config(); err != nil {
		return err
	}
	ev.Trials = slicesx.SetLength(ev.Trials, ndata)
	for di := range ndata {
		ts := &ev.Trials[di]
		ts.Sac = ev.Render.Sac
		ts.Sac.Table = nil // each makes its own
		ts.Sac.Rand = ev.Rand
		if ts.Obj.Group == nil {
			ts.Obj.Group = xyz.NewGroup(ev.Render.Scene)
			ts.Obj.Group.SetName(fmt.Sprintf("obj-%d", di))
		}
	}
	ev.V1c.Config(ndata)

	ev.CurStates = make(map[string]*tensor.Float32)
	ev.CurStates["EyePos"] = tensor.NewFloat32(ndata, 21, 21)
	ev.CurStates["SacPlan"] = tensor.NewFloat32(ndata, 11, 11)
	ev.CurStates["Saccade"] = tensor.NewFloat32(ndata, 11, 11)
	ev.CurStates["ObjVel"] = tensor.NewFloat32(ndata, 11, 11)
	return nil
}

func (ev *Env) Init(run int) {
	if ev.RunRandSeed == 0 {
		ev.RunRandSeed = 173
	}
	ev.Rand.Seed(ev.RunRandSeed * (int64(run) + 1))
	ev.Render.Init()
	for di := range ev.NData {
		ev.Trials[di].Sac.Init()
	}
	ev.TrialCtr.Init()
	ev.TrialCtr.Cur = -ev.NData // first Step increments to 0
	ev.Tick.Init()
	ev.Tick.Cur = -1
}

// NewObjs loads new objects for all trials, using [Obj3DSac.NextObj].
func (ev *Env) NewObjs() error {
	sc := ev.Render.Scene
	for di := range ev.NData {
		ev.Trials[di].Obj.Group.DeleteChildren()
	}
	sc.ResetMeshes()
	sc.Textures.Reset()
	var errs []error
	for di := range ev.NData {
		errs = append(errs, ev.Trials[di].Obj.Open(&ev.Render, ev.Render.NextObj()))
	}
	sc.Rebuild()
	sc.UpdateMeshBBox()
	for di := range ev.NData {
		ev.Trials[di].Obj.UpdateSize(&ev.Render)
	}
	return errors.Join(errs...)
}

// RenderTrial renders the image for the given trial, with all other
// trials' objects hidden.
func (ev *Env) RenderTrial(di int) error {
	for i := range ev.NData {
		if i != di {
			ev.Trials[i].Obj.Hide(&ev.Render)
		}
	}
	ts := &ev.Trials[di]
	ts.Obj.Position(&ev.Render, &ts.Sac)
	ev.Render.FixateSac(&ts.Sac)
	img := ev.Render.Scene.RenderGrabImage()
	if img == nil {
		return errors.New("obj3dsac.Env: Render failed to get image")
	}
	ts.Image = img
	return nil
}

// EncodePops encodes population codes from current saccade state.
func (ev *Env) EncodePops(di int) {
	sac := &ev.Trials[di].Sac
	encode := func(name string, pop *popcode.TwoD, val math32.Vector2) {
		ps := ev.CurStates[name].SubSpace(di).(*tensor.Float32)
		pop.Encode(ps, val, popcode.Set)
	}
	encode("EyePos", &ev.EyePop, sac.EyePos)
	encode("SacPlan", &ev.SacPop, sac.SacPlan)
	encode("Saccade", &ev.SacPop, sac.Saccade)
	encode("ObjVel", &ev.ObjVelPop, sac.ObjVel)
}

// CurTick returns the current tick within the trajectory.
func (ev *Env) CurTick() int { return ev.Tick.Cur }

// TrialCat returns the category of the object for given data parallel index.
func (ev *Env) TrialCat(di int) string { return ev.Trial(di).Obj.Cat }

func (ev *Env) String() string {
	return ev.TrialName(0)
}

// TrialName returns the string rep of the env state
func (ev *Env) TrialName(di int) string {
	ts := ev.Trial(di)
	return fmt.Sprintf("%s:%s_%d", ts.Obj.Cat, ts.Obj.Obj, ev.Tick.Cur)
}

func (ev *Env) Step() bool {
	newTraj := false
	for di := range ev.NData {
		ts := &ev.Trials[di]
		ts.Sac.Step()
		if di == 0 {
			newTraj = ts.Sac.NewTraj || ev.Tick.Cur < 0
		}
	}
	ev.Tick.Set(ev.Trials[0].Sac.Tick.Cur)
	if newTraj {
		ev.TrialCtr.Cur += ev.NData
		errors.Log(ev.NewObjs())
	}
	imgs := make([]image.Image, ev.NData)
	for di := range ev.NData {
		errors.Log(ev.RenderTrial(di))
		ev.EncodePops(di)
		imgs[di] = ev.Trials[di].Image
	}
	ev.V1c.RunImages(imgs...)
	return true
}

func (ev *Env) State(element string) tensor.Values {
	switch element {
	case "V1m": // todo: L and M actually
		return &ev.V1c.V1cParams[0].Output
	case "V1h":
		return &ev.V1c.V1cParams[1].Output
	default:
		return ev.CurStates[element]
	}
}

// Compile-time check that implements Env interface
var _ env.Env = (*Env)(nil)
