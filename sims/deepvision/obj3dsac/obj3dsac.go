// Copyright (c) 2020, The Emergent Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Package obj3dsac generates renderings of 3D objects with saccadic eye
// movements ([Obj3DSac]), and provides an env that renders them live
// for data-parallel trials ([Env]).
//
// This package is a copy of github.com/emer/envs/v2/obj3dsac, with the
// obj3d and saccade packages included: sync changes manually.
package obj3dsac

//go:generate core generate -add-types

import (
	"fmt"
	"image"
	"image/color"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"cogentcore.org/core/base/errors"
	"cogentcore.org/core/base/imagex"
	"cogentcore.org/core/base/iox/jsonx"
	"cogentcore.org/core/colors"
	"cogentcore.org/core/math32"
	"cogentcore.org/core/xyz"
	_ "cogentcore.org/core/xyz/io/obj" // .obj file decoder
	"cogentcore.org/lab/base/randx"
	"cogentcore.org/lab/table"
	"cogentcore.org/lab/tensor"
	"github.com/emer/emergent/v2/env"
)

// LogPrec is precision for saving float values in the data table.
const LogPrec = 4

// Obj3DSac generates renderings of 3D objects with saccadic eye movements.
// Object is moved around using Sac positions relative to 0,0,0 origin
// and Camera is at 0,0,Z with rotations based on saccade movements.
// Can save a table of saccade data plus image file names to use for
// offline training of models on a cluster using this code, or
// incorporate into an env for more dynamic uses.
type Obj3DSac struct {

	// Objs is the list of 3D objects.
	Objs Obj3D

	// Sac is the saccade control.
	Sac Saccade

	// SaveDir is the base directory for saving files: train or test
	// subdirectories are created within it.
	SaveDir string

	// SaveFiles saves images (in epoch-wise subdirs) and data.tsv file
	// with saccade position data and image name, to SaveDir.
	SaveFiles bool

	// NTrials is the number of trials per epoch, for saving.
	NTrials int

	// NEpcs is the number of epochs.
	NEpcs int

	// Train uses the training set of objects if true, else test.
	Train bool

	// ObjFiles, if set, is the list of objects to present instead of
	// the Objs training or test set, as cat/file.obj relative to
	// ObjFilesPath. The category can be a pair of categories,
	// as catA-catB (e.g., for morphs between objects).
	ObjFiles []string

	// ObjFilesPath is the directory for ObjFiles.
	ObjFilesPath string

	// Sequential presents objects in sequential order; else permuted.
	Sequential bool

	// FOV is the field of view for camera.
	FOV float32

	// ImgSize is the size of image to render.
	ImgSize image.Point

	// CamPos is the camera position: object is positioned around 0,0,0.
	CamPos math32.Vector3

	// Background is the background color.
	Background color.RGBA

	// ZOffScale multiplies the object XYtrg - XYsz to set Zoff
	// to keep general size of objects about the same.
	ZOffScale float32

	// ZOffXYtrg is the target XYsz for z offset scaling.
	ZOffXYtrg float32

	// XYPosScale is the multiplier for X,Y positions from saccade.
	XYPosScale float32

	// Rot3D is how much to rotate along each axis, in degrees per step.
	Rot3D math32.Vector3

	// ObjIndex is the index in objs list of current object.
	ObjIndex int

	// Order to present items (permuted or sequential).
	Order []int

	// Cur is the current object state.
	Cur ObjState

	// Trial is the current trial, for saving.
	Trial env.Counter `edit:"-"`

	// Epoch is the current epoch, for saving.
	Epoch env.Counter `edit:"-"`

	// CurSaveDir is the current directory to save files into
	// (SaveDir/train or SaveDir/test).
	CurSaveDir string `edit:"-"`

	// ImgFile is the name of the image file.
	ImgFile string `edit:"-"`

	// Image is the current rendered image in specified size.
	Image image.Image `display:"-"`

	// Scene is the offscreen 3D scene.
	Scene *xyz.Scene `display:"-"`

	// Table has the current trial data, for saving.
	Table *table.Table `display:"-"`

	// File is the data.tsv save file.
	File *os.File `display:"-"`

	// StopNow is a flag to stop running.
	StopNow bool `display:"-"`

	// IsRunning is true when running.
	IsRunning bool `display:"-"`

	// Rand is the random number generator, shared with Objs and Sac.
	// Uses the global generator if not set prior to Config.
	Rand randx.Rand `display:"-"`
}

func (ob *Obj3DSac) Defaults() {
	hdir, _ := os.UserHomeDir()
	// see README.md for download info
	ob.Objs.Path = filepath.Join(hdir, "ccn_images/CU3D_100_plus_models_obj")
	ob.Objs.NTestPerCat = 2
	ob.Objs.OpenCatPropsFS(Content, CU3DCatPropsFile)
	ob.Sac.Defaults()
	ob.Sac.TrajLenRange.Set(8, 8)
	ob.SaveDir = "images"
	ob.NTrials = 64
	ob.NEpcs = 1000
	ob.Train = true
	ob.FOV = 50
	ob.ImgSize = image.Point{256, 256}
	ob.CamPos.Z = 3                                // set to have object take about 1/2 of width of display overall
	ob.Background = color.RGBA{103, 176, 255, 255} // sky blue
	ob.ZOffScale = 2
	ob.ZOffXYtrg = 0.6
	ob.XYPosScale = 1.5
	ob.Rot3D.Set(0, 5, 0.5)
}

// Config opens the objects, configures the scene and calls Init.
func (ob *Obj3DSac) Config() error {
	if ob.Rand == nil {
		ob.Rand = randx.NewGlobalRand()
	}
	ob.Objs.Rand = ob.Rand
	ob.Sac.Rand = ob.Rand
	if len(ob.ObjFiles) == 0 { // otherwise Objs are not used, and may not be there
		if err := ob.Objs.Open(); err != nil {
			return err
		}
		// ob.Objs.DeleteCats(ObjsBigSlow) // avoid!
		ob.Objs.SelectCats(Objs20)
		ob.Objs.SelectObjs(Objs20orig) // not full
	}
	if ob.Scene == nil {
		ob.ConfigScene()
	}
	ob.Init()
	return nil
}

// ConfigScene makes the offscreen Scene for rendering.
func (ob *Obj3DSac) ConfigScene() {
	sc := xyz.NewOffscreenScene()
	ob.Scene = sc
	sc.SetSize(ob.ImgSize)
	sc.Background = colors.Uniform(ob.Background)
	sc.Camera.FOV = ob.FOV
	sc.Camera.Pose.Pos = ob.CamPos
	sc.Camera.LookAt(math32.Vector3{}, math32.Vec3(0, 1, 0)) // defaults to looking at origin
	dir := xyz.NewDirectional(sc, "dir", 1, xyz.DirectSun)
	dir.Pos.Set(0, 1, 1) // default: 0,1,1 = above and behind us (we are at 0,0,X)
	ob.Cur.Group = xyz.NewGroup(sc)
	ob.Cur.Group.SetName("obj-gp")
}

// ObjList returns the object list to use (Train or Test)
func (ob *Obj3DSac) ObjList() []string {
	if len(ob.ObjFiles) > 0 {
		return ob.ObjFiles
	}
	if ob.Train {
		return ob.Objs.FlatTrain
	}
	return ob.Objs.FlatTest
}

// ObjPath returns the directory for the objects in ObjList.
func (ob *Obj3DSac) ObjPath() string {
	if len(ob.ObjFiles) > 0 {
		return ob.ObjFilesPath
	}
	return ob.Objs.Path
}

// Init restarts counters
func (ob *Obj3DSac) Init() {
	ob.ObjIndex = -1
	nobj := len(ob.ObjList())
	ob.Order = ob.Rand.Perm(nobj)
	ob.Sac.Init()
}

// OpenObj opens object from file path, relative to ObjPath,
// replacing any existing object.
func (ob *Obj3DSac) OpenObj(obj string) error {
	sc := ob.Scene
	ob.Cur.Group.DeleteChildren()
	sc.ResetMeshes()
	sc.Textures.Reset()
	fmt.Printf("Epc: %d \t Trial: %d \t Opening object: %s\n", ob.Epoch.Cur, ob.Trial.Cur, obj)
	err := ob.Cur.Open(ob, obj)
	sc.Rebuild()
	sc.UpdateMeshBBox()
	ob.Cur.UpdateSize(ob)
	return err
}

// Render generates image from current object, saving to Image
func (ob *Obj3DSac) Render() error {
	img := ob.Scene.RenderGrabImage()
	if img == nil {
		return errors.New("obj3dsac: Render failed to get image")
	}
	ob.Image = img
	return nil
}

// Position puts object into position according to saccade state.
func (ob *Obj3DSac) Position() {
	ob.Cur.Position(ob, &ob.Sac)
}

// Fixate moves eyes to fixate on eye position
func (ob *Obj3DSac) Fixate() {
	ob.FixateSac(&ob.Sac)
}

// FixateSac moves eyes to fixate on eye position from given saccade state.
func (ob *Obj3DSac) FixateSac(sac *Saccade) {
	trg := math32.Vector3{}
	trg.X = sac.EyePos.X * ob.XYPosScale
	trg.Y = sac.EyePos.Y * ob.XYPosScale
	ob.Scene.Camera.LookAt(trg, math32.Vec3(0, 1, 0))
}

// NextObj returns the next object to show from the ObjList,
// using ObjIndex and Order, re-permuting the order after each pass.
func (ob *Obj3DSac) NextObj() string {
	list := ob.ObjList()
	ob.ObjIndex++
	if ob.ObjIndex >= len(list) {
		ob.ObjIndex = 0
		randx.PermuteInts(ob.Order, ob.Rand)
	}
	idx := ob.ObjIndex
	if !ob.Sequential {
		idx = ob.Order[ob.ObjIndex]
	}
	return list[idx]
}

// Step iterates to next item
func (ob *Obj3DSac) Step() {
	ob.Sac.Step()
	if ob.Sac.NewTraj || ob.ObjIndex < 0 {
		if err := ob.OpenObj(ob.NextObj()); err != nil {
			ob.Stop()
			return
		}
		if ob.Trial.Incr() {
			if ob.Epoch.Incr() {
				ob.Stop()
				return
			}
		}
	}
	ob.Position()
	ob.Fixate()
	err := ob.Render()
	if err != nil {
		ob.Stop()
	}
	ob.SaveTick()
}

// Run runs full set of Save trials / epochs
func (ob *Obj3DSac) Run() {
	ob.Trial.Max = ob.NTrials
	ob.Epoch.Max = ob.NEpcs
	ob.Trial.Init()
	ob.Trial.Cur = -1 // gets inc to 0 at start
	ob.Epoch.Init()

	ob.Table = table.New("Obj3DSacTable")
	ob.ConfigTable(ob.Table)
	ob.Table.SetNumRows(1) // just re-use same row.. fine..

	if ob.Train {
		ob.CurSaveDir = filepath.Join(ob.SaveDir, "train")
	} else {
		ob.CurSaveDir = filepath.Join(ob.SaveDir, "test")
	}

	var err error
	os.MkdirAll(ob.CurSaveDir, 0755)

	ob.File, err = os.Create(filepath.Join(ob.CurSaveDir, "data.tsv"))
	if errors.Log(err) != nil {
		return
	}
	defer func() {
		ob.File.Close()
		ob.File = nil
	}()

	errors.Log(jsonx.Save(ob.ObjList(), filepath.Join(ob.CurSaveDir, "objs.json")))
	errors.Log(jsonx.Save(ob.Objs.Cats, filepath.Join(ob.CurSaveDir, "cats.json")))

	ob.SaveFiles = true
	ob.IsRunning = true

	for {
		ob.Step()
		if ob.StopNow {
			ob.StopNow = false
			break
		}
	}
	ob.IsRunning = false
}

// Stop tells the sim to stop running
func (ob *Obj3DSac) Stop() {
	ob.StopNow = true
}

// ConfigTable configures the table for saving trial data.
func (ob *Obj3DSac) ConfigTable(dt *table.Table) {
	tensor.SetPrecision(dt, LogPrec)

	dt.AddIntColumn("Epoch")
	dt.AddIntColumn("Trial")
	dt.AddIntColumn("Tick")
	dt.AddIntColumn("SacTick")
	dt.AddStringColumn("Cat")
	dt.AddStringColumn("Obj")
	dt.AddStringColumn("ImgFile")
	dt.AddFloat32Column("ObjPos", 2)
	dt.AddFloat32Column("ObjViewPos", 2)
	dt.AddFloat32Column("ObjVel", 2)
	dt.AddFloat32Column("ObjPosNext", 2)
	dt.AddFloat32Column("ObjRot", 3)
	dt.AddFloat32Column("EyePos", 2)
	dt.AddFloat32Column("SacPlan", 2)
	dt.AddFloat32Column("Saccade", 2)
}

// SaveTick saves the current tick, if saving
func (ob *Obj3DSac) SaveTick() {
	if !ob.SaveFiles || ob.Table == nil {
		return
	}
	sc := &ob.Sac

	epc := ob.Epoch.Cur
	trl := ob.Trial.Cur
	tick := sc.Tick.Cur

	obj := strings.Split(ob.Cur.Obj, "/")[1]

	epcdir := fmt.Sprintf("epc_%04d", epc)
	imgdir := filepath.Join(ob.CurSaveDir, epcdir)
	os.MkdirAll(imgdir, 0755)

	ob.ImgFile = fmt.Sprintf("%s/img_%04d_%03d_%d.jpg", epcdir, epc, trl, tick)

	errors.Log(imagex.Save(ob.Image, filepath.Join(ob.CurSaveDir, ob.ImgFile)))

	dt := ob.Table
	row := 0

	dt.Column("Epoch").SetFloatRow(float64(epc), row, 0)
	dt.Column("Trial").SetFloatRow(float64(trl), row, 0)
	dt.Column("Tick").SetFloatRow(float64(tick), row, 0)
	dt.Column("SacTick").SetFloatRow(float64(sc.SacTick.Cur), row, 0)
	dt.Column("Cat").SetStringRow(ob.Cur.Cat, row, 0)
	dt.Column("Obj").SetStringRow(obj, row, 0)
	dt.Column("ImgFile").SetStringRow(ob.ImgFile, row, 0)

	for _, cn := range Vec2Columns {
		if dt.ColumnIndex(cn) >= 0 {
			SetVec2Row(dt, cn, row, sc.Vec2(cn))
		}
	}
	rc := dt.Column("ObjRot")
	rc.SetFloatRow(float64(ob.Cur.Rot.X), row, 0)
	rc.SetFloatRow(float64(ob.Cur.Rot.Y), row, 1)
	rc.SetFloatRow(float64(ob.Cur.Rot.Z), row, 2)

	if ob.File != nil {
		if trl == 0 && epc == 0 && tick == 0 {
			dt.WriteCSVHeaders(ob.File, tensor.Tab)
		}
		dt.WriteCSVRow(ob.File, row, tensor.Tab)
	}
}

// String returns a description of the current state.
func (ob *Obj3DSac) String() string {
	return ob.Cur.Obj + " tick: " + strconv.Itoa(ob.Sac.Tick.Cur)
}
