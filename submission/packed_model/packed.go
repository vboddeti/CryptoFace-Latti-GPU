package main

import "C"
import (
	"math"
	"runtime/cgo"
	"unsafe"

	"github.com/cipherflow-fhe/lattigo/ckks"
)

// The native adapter only passes owned buffers of uint64 coefficients. The
// scale is kept separately so all three CKKS plaintext forms round-trip.
//export WritePackedPlaintext
func WritePackedPlaintext(handle uint64, words *uint64, count int, scale *float64) int {
	var plain *ckks.Plaintext
	switch value := cgo.Handle(handle).Value().(type) {
	case *ckks.Plaintext:
		plain = value
	case *ckks.PlaintextRingT:
		plain = (*ckks.Plaintext)(value)
	case *ckks.PlaintextMul:
		plain = (*ckks.Plaintext)(value)
	default:
		return 0
	}
	if len(plain.Value.Buff) != count {
		return 0
	}
	copy(unsafe.Slice(words, count), plain.Value.Buff)
	*scale = plain.Scale
	return 1
}

//export ReadPackedPlaintext
func ReadPackedPlaintext(paramHandle uint64, kind int, level int, scale float64, words *uint64, count int) uint64 {
	params := get_object[ckks.Parameters](paramHandle)
	if level < 0 || level > params.MaxLevel() || count != params.N()*(level+1) ||
		scale <= 0 || math.IsNaN(scale) || math.IsInf(scale, 0) {
		return 0
	}
	var plain *ckks.Plaintext
	var object any
	switch kind {
	case 1:
		if level != 0 {
			return 0
		}
		value := ckks.NewPlaintextRingT(*params, scale)
		object, plain = value, (*ckks.Plaintext)(value)
	case 2:
		value := ckks.NewPlaintext(*params, level, scale)
		object, plain = value, value
	case 3:
		value := ckks.NewPlaintextMul(*params, level, scale)
		object, plain = value, (*ckks.Plaintext)(value)
	default:
		return 0
	}
	copy(plain.Value.Buff, unsafe.Slice(words, count))
	return insert_object(object)
}
