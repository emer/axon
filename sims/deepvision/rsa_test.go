// Copyright (c) 2026, The Emergent Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package deepvision

import (
	"math/rand/v2"
	"path/filepath"
	"testing"

	"cogentcore.org/lab/tensorfs"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestOpenRActs checks that the running average activity is the same after
// saving and opening it, without a GUI.
func TestOpenRActs(t *testing.T) {
	newSim := func() (*Sim, *tensorfs.Node) {
		root, err := tensorfs.NewDir("Root")
		require.NoError(t, err)
		ss := &Sim{Root: root, Current: root.Dir("Current")}
		return ss, ss.Current.Dir(Train.String()).Dir("RSA").Dir("RAvgs")
	}
	from, ravgs := newSim()
	rnd := rand.New(rand.NewPCG(5, 6))
	want := make(map[string][]float64)
	for _, cat := range Objs {
		vals := ravgs.Dir("TE").Float64(cat, 5, 6).Values
		for i := range vals {
			vals[i] = rnd.Float64()
			want[cat] = append(want[cat], vals[i])
		}
	}
	fname := filepath.Join(t.TempDir(), "RSARActs.tar.gz")
	require.NoError(t, from.RSASaveRActs(fname))

	to, ravgs := newSim()
	require.NoError(t, to.openRActs(fname))
	for _, cat := range Objs {
		got := ravgs.Dir("TE").Float64(cat)
		assert.Equal(t, []int{5, 6}, got.ShapeSizes(), cat)
		assert.Equal(t, want[cat], got.Values, cat)
	}
	assert.Error(t, to.openRActs(fname+".none"))
}
