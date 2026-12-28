// Copyright (c) 2026, The Emergent Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package deepvision

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"cogentcore.org/lab/table"
	"cogentcore.org/lab/tensor"
	"cogentcore.org/lab/tensorfs"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// refMean returns the mean of the values that are not NaN, or NaN if none.
func refMean(vals []float64) float64 {
	sum, n := 0.0, 0.0
	for _, v := range vals {
		if !math.IsNaN(v) {
			sum += v
			n++
		}
	}
	return sum / n
}

func assertSame(t *testing.T, want, got float64, msg ...any) {
	t.Helper()
	if math.IsNaN(want) {
		assert.True(t, math.IsNaN(got), append([]any{"want NaN, got", got}, msg...)...)
		return
	}
	assert.InDelta(t, want, got, 1e-6, msg...)
}

// TestMorphStats checks all of the stats of the trials, epoch and curve
// for random attractor states.
func TestMorphStats(t *testing.T) {
	const ntrials = 200
	rnd := rand.New(rand.NewPCG(3, 4))
	root, err := tensorfs.NewDir("Root")
	require.NoError(t, err)
	dir, epochDir, curveDir := root.Dir("Morphs"), root.Dir("Epoch"), root.Dir("Curve")
	want := map[string][]float64{}
	var ts, ticks []float64
	for tr := range ntrials {
		p := []float64{0.3, 0.4, 0.5, 0.6, 0.7}[rnd.IntN(5)]
		tick := float64(tr % 4)
		ts, ticks = append(ts, p), append(ticks, tick)
		dir.Float64("T").AppendRowFloat(p)
		dir.Float64("Tick").AppendRowFloat(tick)

		w := map[string]float64{}
		for _, st := range morphLayerStats {
			w[st] = math.NaN()
		}
		st, sa, sb := rnd.IntN(4)-1, rnd.IntN(4)-1, rnd.IntN(4)-1
		w["State"], w["StateA"], w["StateB"], w["Captured"] = float64(st), float64(sa), float64(sb), 1
		if st == -1 {
			w["Captured"] = 0
		}
		if sa != -1 && sb != -1 && sa != sb {
			w["AttrA"], w["AttrB"], w["AttrOther"], w["AttrNone"] = 0, 0, 0, 0
			choice := map[int]string{sa: "AttrA", sb: "AttrB", -1: "AttrNone"}[st]
			if choice == "" {
				choice = "AttrOther"
			}
			w[choice] = 1
			if p < 0.5 {
				w["AttrMajor"], w["AttrMinor"] = w["AttrA"], w["AttrB"]
			} else if p > 0.5 {
				w["AttrMajor"], w["AttrMinor"] = w["AttrB"], w["AttrA"]
			}
		}
		got := attrStats(p, st, sa, sb)
		assert.Len(t, got, len(morphLayerStats)-1)
		for _, nm := range morphLayerStats {
			if nm == "PrevState" { // not from attrStats
				continue
			}
			v, ok := got[nm]
			require.True(t, ok, nm)
			assertSame(t, w[nm], v, nm, tr)
			want[nm] = append(want[nm], w[nm])
			dir.Float64("TE_" + nm).AppendRowFloat(v)
		}
	}

	at := func(st string, include func(tr int) bool) []float64 {
		var vals []float64
		for tr, v := range want[st] {
			if ticks[tr] == MorphTick && include(tr) {
				vals = append(vals, v)
			}
		}
		return vals
	}
	morphEpoch(dir, epochDir, "TE")
	ss := &Sim{}
	ss.morphCurve(dir, curveDir, []string{"TE"})
	assert.Equal(t, []float64{0.3, 0.4, 0.5, 0.6, 0.7}, curveDir.Float64("T").Values)
	for _, st := range morphCurveStats {
		assertSame(t, refMean(at(st, func(int) bool { return true })), epochDir.Float64("TE_"+st).Float1D(0), st)
		for i, p := range curveDir.Float64("T").Values {
			w := refMean(at(st, func(tr int) bool { return ts[tr] == p }))
			assertSame(t, w, curveDir.Float64("TE_"+st).Float1D(i), "curve", st, p)
		}
	}
}

// TestMorphAttractors checks that the states of saturated activity patterns
// with noise are those of the patterns that they were made from, with the mean
// activity in each, and that weaker graded activity is not in any state.
func TestMorphAttractors(t *testing.T) {
	const npats, nunits, non = 4, 100, 10
	rnd := rand.New(rand.NewPCG(5, 6))
	ma := NewMorphAttractors("TE", nunits, 0.8, 0.7)
	stateOf := map[int]int{} // pattern -> state
	sums, ns := make([][]float64, npats), make([]int, npats)
	for i := range sums {
		sums[i] = make([]float64, nunits)
	}
	for tr := range 200 {
		pat := rnd.IntN(npats)
		act := tensor.NewFloat32(10, 10)
		graded := tr%5 == 4
		for u := range nunits {
			switch {
			case graded:
				act.Values[u] = 0.6 * rnd.Float32()
			case u/non == pat: // different units for each
				act.Values[u] = 0.8 + 0.2*rnd.Float32()
			default:
				act.Values[u] = 0.05 * rnd.Float32()
			}
		}
		st := ma.State(act)
		if graded {
			assert.Less(t, Saturation(act), 0.5)
			assert.Equal(t, -1, st)
			continue
		}
		assert.Equal(t, 1.0, Saturation(act))
		want, ok := stateOf[pat]
		if !ok {
			want = len(stateOf) // in order
			stateOf[pat] = want
		}
		assert.Equal(t, want, st)
		ns[want]++
		for u := range nunits {
			sums[want][u] += float64(act.Values[u])
		}
	}
	require.Len(t, stateOf, npats)
	assert.Equal(t, ns, ma.N)
	for i, sum := range sums {
		for u, v := range sum {
			assert.InDelta(t, v/float64(ns[i]), ma.Patterns.Value(i, u), 1e-9)
		}
	}
	assert.Equal(t, -1, ma.State(tensor.NewFloat32(10, 10))) // no activity
	assert.Equal(t, 0.0, Saturation(tensor.NewFloat32(10, 10)))

	for tick, st := range []int{2, -1, 0} {
		ma.SetObjState("car", tick, st)
		ma.SetObjState("car", tick, 3) // only the first presentation counts
		assert.Equal(t, st, ma.ObjState("car", tick))
	}
	assert.Equal(t, -1, ma.ObjState("car", 3))
	assert.Equal(t, -1, ma.ObjState("fish", 0))
}

// TestMorphShuffles checks that the objects are presented first, and then
// all of the objects and morphs in each of the random orders.
func TestMorphShuffles(t *testing.T) {
	ss := &Sim{Config: &Config{}}
	ss.Morphs = table.New("Morphs")
	obj := ss.Morphs.AddStringColumn("Obj")
	ss.Morphs.SetNumRows(20)
	var morphs []string
	for i := range 20 {
		obj.SetString1D(fmt.Sprintf("m%d", i), i)
		morphs = append(morphs, fmt.Sprintf("m%d", i))
	}
	ss.morphObjFiles = []string{"a", "b", "c"}
	all := append(slices.Clone(ss.morphObjFiles), morphs...)
	assert.Equal(t, all, ss.MorphFiles())

	ss.Config.Env.MorphShuffles = 3
	fs := ss.MorphFiles()
	assert.Equal(t, fs, ss.MorphFiles())
	require.Len(t, fs, 3+3*23)
	assert.Equal(t, ss.morphObjFiles, fs[:3])
	for i := range 3 {
		pass := fs[3+i*23 : 3+(i+1)*23]
		assert.ElementsMatch(t, all, pass)
		assert.NotEqual(t, all, pass)
		if i > 0 {
			assert.NotEqual(t, fs[3:26], pass)
		}
	}
	ss.Config.Env.MorphSeed = 1
	assert.NotEqual(t, fs, ss.MorphFiles())
}
