// Copyright (c) 2026, The Emergent Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package deepvision

import (
	"math"
	"math/rand/v2"
	"path/filepath"
	"slices"
	"strconv"
	"testing"

	"cogentcore.org/lab/stats/cluster"
	"cogentcore.org/lab/tensor"
	"cogentcore.org/lab/tensorfs"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// The functions here compute the morph stats with a plain loop over single
// values, as a reference for the tensor math of morphs.goal and morphclust.goal.

func refCosine(a, b []float64) float64 {
	var ab, aa, bb float64
	for i := range a {
		ab += a[i] * b[i]
		aa += a[i] * a[i]
		bb += b[i] * b[i]
	}
	return ab / math.Sqrt(aa*bb)
}

func refCorrelation(a, b []float64) float64 {
	n := float64(len(a))
	var ma, mb float64
	for i := range a {
		ma += a[i] / n
		mb += b[i] / n
	}
	ac, bc := make([]float64, len(a)), make([]float64, len(b))
	for i := range a {
		ac[i], bc[i] = a[i]-ma, b[i]-mb
	}
	return refCosine(ac, bc)
}

func refSilhouette(dist [][]float64, clust []int) float64 {
	nclust := slices.Max(clust) + 1
	sum := 0.0
	for i, ci := range clust {
		dsum, n := make([]float64, nclust), make([]float64, nclust)
		for j, cj := range clust {
			if j != i {
				dsum[cj] += dist[i][j]
				n[cj]++
			}
		}
		if n[ci] == 0 {
			continue // singleton: 0
		}
		a, b := dsum[ci]/n[ci], math.Inf(1)
		for c := range nclust {
			if c != ci && n[c] > 0 {
				b = min(b, dsum[c]/n[c])
			}
		}
		if mx := max(a, b); mx > 0 && !math.IsInf(b, 1) {
			sum += (b - a) / mx
		}
	}
	return sum / float64(len(clust))
}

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

// testProtos returns prototypes for all but 3 of the categories, which are
// noisy versions of ngroups patterns.
func testProtos(rnd *rand.Rand, ngroups, nunits int, noise float64) *tensor.Float64 {
	protos := tensor.NewFloat64(len(Objs), nunits)
	bases := make([][]float64, ngroups)
	for g := range bases {
		for range nunits {
			bases[g] = append(bases[g], rnd.Float64())
		}
	}
	for i := range Objs {
		if i == 0 || i == 7 || i == len(Objs)-1 {
			continue
		}
		for j := range nunits {
			protos.Set(bases[i%ngroups][j]+noise*rnd.Float64(), i, j)
		}
	}
	return protos
}

func testRow(tsr *tensor.Float64, i int) []float64 {
	n := tsr.DimSize(1)
	return tsr.Values[i*n : (i+1)*n]
}

// TestMorphClusters checks the clusters for random prototypes.
func TestMorphClusters(t *testing.T) {
	rnd := rand.New(rand.NewPCG(1, 2))
	for _, noise := range []float64{0.2, 1, 3} {
		for _, nclust := range []int{0, 1, 5, 1000} {
			protos := testProtos(rnd, 4, 30, noise)
			orig := protos.Clone().(*tensor.Float64)
			mc := NewMorphClusters("V1m", protos, nclust)
			assert.Equal(t, orig.Values, protos.Values, "the prototypes are not changed")

			var cats []int // that have a prototype
			for i := range Objs {
				if i != 0 && i != 7 && i != len(Objs)-1 {
					cats = append(cats, i)
				}
			}
			n := len(cats)
			dist := make([][]float64, n)
			dmat := tensor.NewFloat64(n, n)
			for i, ci := range cats {
				dist[i] = make([]float64, n)
				for j, cj := range cats {
					if i != j {
						dist[i][j] = 1 - refCorrelation(testRow(protos, ci), testRow(protos, cj))
					}
					dmat.Set(dist[i][j], i, j)
				}
			}
			root := cluster.Cluster(cluster.Avg, dmat, tensor.NewString(n))
			ks := []int{min(nclust, n)}
			if nclust == 0 {
				ks = nil
				for k := 2; k < n; k++ {
					ks = append(ks, k)
				}
			}
			var best []int
			sil := math.Inf(-1)
			for _, k := range ks {
				cl := make([]int, n)
				for i, c := range cutTree(root, k, n).Values {
					cl[i] = c
				}
				assert.Equal(t, k, slices.Max(cl)+1)
				if s := refSilhouette(dist, cl); s > sil {
					sil, best = s, cl
				}
			}
			require.Equal(t, slices.Max(best)+1, mc.NClusters)
			assertSame(t, sil, mc.Silhouette, "silhouette", noise, nclust)
			assert.Equal(t, []int{len(Objs), mc.NClusters}, mc.Members.ShapeSizes())
			assert.Equal(t, []int{mc.NClusters, 30}, mc.Protos.ShapeSizes())
			assert.Equal(t, -1, mc.CatCluster(Objs[0]))
			assert.Equal(t, -1, mc.CatCluster("none"))
			for i, ci := range cats {
				assert.Equal(t, best[i], mc.CatCluster(Objs[ci]))
			}
			// in the order of the clusters, then those without a prototype
			oc := mc.ObjCats()
			sorted := slices.Sorted(slices.Values(mc.Order))
			assert.Len(t, slices.Compact(sorted), len(Objs))
			for i, oi := range mc.Order {
				assert.Equal(t, ObjCat{Objs[oi], strconv.Itoa(mc.CatCluster(Objs[oi]))}, oc[i])
				if i > 0 && i < n {
					assert.GreaterOrEqual(t, mc.CatCluster(Objs[oi]), mc.CatCluster(Objs[mc.Order[i-1]]))
				}
			}
			assert.Equal(t, []int{0, 7, len(Objs) - 1}, mc.Order[n:])
			for c := range mc.NClusters {
				for u := range 30 {
					var vals []float64
					for i, ci := range cats {
						if best[i] == c {
							vals = append(vals, protos.Value(ci, u))
						}
					}
					assertSame(t, refMean(vals), mc.Protos.Value(c, u), "proto", c, u)
				}
			}
		}
	}
	mc := NewMorphClusters("V1m", tensor.NewFloat64(len(Objs), 30), 0)
	assert.Equal(t, 0, mc.NClusters, "no prototypes")
	assert.Equal(t, -1, mc.CatCluster(Objs[3]))
}

// TestMorphStats checks all of the stats of the trials, epoch and curve
// for random activity, with and without clusters.
func TestMorphStats(t *testing.T) {
	const nunits, ntrials = 30, 200
	rnd := rand.New(rand.NewPCG(3, 4))
	for _, has := range []bool{true, false} {
		protos := tensor.NewFloat64(len(Objs), nunits)
		if has {
			protos = testProtos(rnd, 5, nunits, 0.5)
		}
		mc := NewMorphClusters("V1m", protos, 0)
		require.Equal(t, has, mc.NClusters > 0)

		root, err := tensorfs.NewDir("Root")
		require.NoError(t, err)
		dir, cosDir, epochDir, curveDir := root.Dir("Morphs"), root.Dir("Cos"), root.Dir("Epoch"), root.Dir("Curve")
		cosDir.Float64("V1m_Cats").SetShapeSizes(0, len(Objs))
		cosDir.Float64("V1m_Clusts").SetShapeSizes(0, mc.NClusters)

		want := map[string][]float64{}
		var ts, ticks []float64
		nan := math.NaN()
		for tr := range ntrials {
			a := rnd.IntN(len(Objs))
			b := (a + 1 + rnd.IntN(len(Objs)-1)) % len(Objs)
			p := []float64{0.3, 0.4, 0.5, 0.6, 0.7}[rnd.IntN(5)]
			tick := float64(tr % 4)
			ts, ticks = append(ts, p), append(ticks, tick)
			dir.StringValue("CatA").AppendRowString(Objs[a])
			dir.StringValue("CatB").AppendRowString(Objs[b])
			dir.Float64("T").AppendRowFloat(p)
			dir.Float64("Tick").AppendRowFloat(tick)
			act := tensor.NewFloat32(5, 6)
			acts := make([]float64, nunits)
			for u := range nunits {
				act.Values[u] = float32((1-p)*protos.Value(a, u) + p*protos.Value(b, u) + rnd.Float64() - 0.3)
				if tr%50 == 49 {
					act.Values[u] = 0 // no activity
				}
				acts[u] = float64(act.Values[u])
			}
			cosDir.Float64("V1m_Cats").AppendRow(protoCosines(act, mc.CatProtos))
			if has {
				cosDir.Float64("V1m_Clusts").AppendRow(protoCosines(act, mc.Protos))
			}
			w := map[string]float64{}
			for _, st := range morphLayerStats {
				w[st] = nan
			}
			// random attractor states, and what the choice stats should be
			st, sa, sb := rnd.IntN(4)-1, rnd.IntN(4)-1, rnd.IntN(4)-1
			attrStats(dir, "V1m", p, st, sa, sb)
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
			if tr%50 == 49 {
				// the others are checked separately below
				for _, st := range morphLayerStats {
					want[st] = append(want[st], w[st])
				}
				continue
			}

			w["CosA"], w["CosB"] = refCosine(acts, testRow(protos, a)), refCosine(acts, testRow(protos, b))
			if pa, pb := max(w["CosA"], 0), max(w["CosB"], 0); pa+pb > 0 {
				w["PropB"] = pb / (pa + pb)
			}
			ka, kb := mc.CatCluster(Objs[a]), mc.CatCluster(Objs[b])
			if ka >= 0 && kb >= 0 {
				w["SameClust"] = 1
			}
			if ka >= 0 && kb >= 0 && ka != kb {
				w["SameClust"] = 0
				choice, best, other := -1, math.Inf(-1), math.Inf(-1)
				for c := range mc.NClusters {
					v := refCosine(acts, testRow(mc.Protos, c))
					if v > best {
						choice, best = c, v
					}
					switch c {
					case ka:
						w["KCosA"] = v
					case kb:
						w["KCosB"] = v
					default:
						other = max(other, v)
					}
				}
				if !math.IsInf(other, -1) {
					w["KCosOther"] = other
				}
				w["ChoseA"], w["ChoseB"], w["ChoseOther"] = 0, 0, 0
				switch choice {
				case ka:
					w["ChoseA"] = 1
				case kb:
					w["ChoseB"] = 1
				default:
					w["ChoseOther"] = 1
				}
				if p != 0.5 {
					w["Major"], w["Minor"], w["Other"] = w["ChoseA"], w["ChoseB"], w["ChoseOther"]
					if p > 0.5 {
						w["Major"], w["Minor"] = w["ChoseB"], w["ChoseA"]
					}
				}
			}
			for st, v := range w {
				want[st] = append(want[st], v)
			}
		}

		morphStats(dir, cosDir, mc)
		for _, st := range morphLayerStats {
			got := dir.Float64("V1m_" + st)
			require.Equal(t, ntrials, got.Len(), st)
			for tr := range ntrials {
				if tr%50 == 49 && !slices.Contains(attrStatNames, st) {
					if st != "CosA" && st != "CosB" {
						assert.True(t, math.IsNaN(got.Float1D(tr)), "%s is NaN with no activity: %v", st, got.Float1D(tr))
					}
					continue
				}
				assertSame(t, want[st][tr], got.Float1D(tr), st, tr)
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
		morphEpoch(dir, epochDir, "V1m")
		for _, st := range morphEpochStats {
			assertSame(t, refMean(at(st, func(int) bool { return true })), epochDir.Float64("V1m_"+st).Float1D(0), st)
		}
		var xs, ys []float64
		for tr, v := range want["PropB"] {
			if ticks[tr] == MorphTick && !math.IsNaN(v) {
				xs, ys = append(xs, ts[tr]), append(ys, v)
			}
		}
		r := nan
		if len(xs) >= 3 {
			r = refCorrelation(xs, ys)
		}
		assertSame(t, r, epochDir.Float64("V1m_MorphR").Float1D(0), "MorphR")

		ss := &Sim{}
		ss.morphCurve(dir, curveDir, []string{"V1m"})
		assert.Equal(t, []float64{0.3, 0.4, 0.5, 0.6, 0.7}, curveDir.Float64("T").Values)
		for _, st := range morphCurveStats {
			for i, p := range curveDir.Float64("T").Values {
				w := refMean(at(st, func(tr int) bool { return ts[tr] == p }))
				assertSame(t, w, curveDir.Float64("V1m_"+st).Float1D(i), "curve", st, p)
			}
		}
	}
}

// attrStatNames are the stats of [attrStats].
var attrStatNames = []string{"State", "StateA", "StateB", "Captured", "AttrA", "AttrB", "AttrOther", "AttrNone", "AttrMajor", "AttrMinor"}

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

// TestMorphProtos checks that the prototypes are in the rows of their
// categories, and that those missing or of another size are 0.
func TestMorphProtos(t *testing.T) {
	root, err := tensorfs.NewDir("Root")
	require.NoError(t, err)
	assert.Equal(t, make([]float64, len(Objs)*6), morphProtos(root, "V1m", 6).Values)
	ld := root.Dir("V1m")
	for i, v := range ld.Float32(Objs[2], 2, 3).Values {
		ld.Float32(Objs[2]).Values[i] = v + float32(i) + 1
	}
	ld.Float64(Objs[4], 5).SetFloat1D(9, 1) // another size
	protos := morphProtos(root, "V1m", 6)
	assert.Equal(t, []int{len(Objs), 6}, protos.ShapeSizes())
	assert.Equal(t, []float64{1, 2, 3, 4, 5, 6}, testRow(protos, 2))
	assert.Equal(t, make([]float64, 6), testRow(protos, 4))
	assert.Equal(t, make([]float64, 6), testRow(protos, 3))
}

// TestOpenRActs checks that the category prototypes are the same after
// saving and opening the running average activity, without a GUI.
func TestOpenRActs(t *testing.T) {
	newSim := func() (*Sim, *tensorfs.Node) {
		root, err := tensorfs.NewDir("Root")
		require.NoError(t, err)
		ss := &Sim{Root: root, Current: root.Dir("Current")}
		return ss, ss.Current.Dir(Train.String()).Dir("RSA").Dir("RAvgs")
	}
	from, protos := newSim()
	want := testProtos(rand.New(rand.NewPCG(5, 6)), 4, 30, 0.2)
	for i, cat := range Objs {
		copy(protos.Dir("TE").Float64(cat, 5, 6).Values, testRow(want, i))
	}
	fname := filepath.Join(t.TempDir(), "RSARActs.tar.gz")
	require.NoError(t, from.RSASaveRActs(fname))

	to, protos := newSim()
	require.NoError(t, to.openRActs(fname))
	assert.Equal(t, want.Values, morphProtos(protos, "TE", 30).Values)
	assert.Error(t, to.openRActs(fname+".none"))
}
