#include "nns/nns.h"
#include "util.h"
#include <cassert>


typedef TransposeLayer::dim Ldims;

static lid_t add_attention(
		Network& n, const std::string& name,
		len_t len, len_t numG, len_t gSize, len_t decode_len,
		lid_t prev
){

	lid_t Q, K, V, QK, QK_elt, QKV;
	Network::layer_set Ks;
	Q = n.add(NLAYER(name + "_Q", Conv, H=len, W=1, C=numG*gSize), {prev});

	len_t kv_len;
	if(decode_len == 0){
		kv_len = len;
		for(len_t i=0; i<numG; ++i){
			n.add(NLAYER(name + "_K" + std::to_string(i), Conv, C=numG*gSize, K=gSize, H=len, W=1), {prev});
			K = n.add(NLAYER(name + "_Kt" + std::to_string(i), Transpose, K=len, H=gSize, W=1, order[Ldims::C]=Ldims::H, order[Ldims::H]=Ldims::C));
			Ks.push_back(K);
		}
		// K = n.add(NLAYER(name + "_K", PTP, K=numG*len, H=gSize, W=1), Ks);
		V = n.add(NLAYER(name + "_V", Conv, C=numG*gSize, H=len, W=1), {prev});
	}else{
		assert(len == 1);
		kv_len = len + decode_len;

		InputData extK(name + "_Kext", fmap_shape(numG*decode_len, gSize, 1));
		InputData extV(name + "_Vext", fmap_shape(decode_len, numG*gSize, 1));

		for(len_t i=0; i<numG; ++i){
			n.add(NLAYER(name + "_K" + std::to_string(i), Conv, C=numG*gSize, K=gSize, H=len, W=1), {prev});
			K = n.add(NLAYER(name + "_Kt" + std::to_string(i), Transpose, K=len, H=gSize, W=1, order[Ldims::C]=Ldims::H, order[Ldims::H]=Ldims::C));
			Ks.push_back(K);
		}
		K = n.add(NLAYER(name + "_K", PTP, K=numG*kv_len, H=gSize, W=1), Ks, 0, {extK});
		Ks = {K};
		V = n.add(NLAYER(name + "_V", Conv, C=numG*gSize, H=len, W=1), {prev});
		V = n.add(NLAYER(name + "_Vt1", Transpose, K=len, H=numG*gSize, W=1, order[Ldims::C]=Ldims::H, order[Ldims::H]=Ldims::C), {V});
		V = n.add(NLAYER(name + "_Vt2", Transpose, K=numG*gSize, H=kv_len, W=1, order[Ldims::C]=Ldims::H, order[Ldims::H]=Ldims::C), {V}, 0, {extV});
	}
	QK = n.add(NLAYER(name + "_QK", GroupConv, H=len, W=1, C=numG*gSize, K = numG*kv_len, G=numG), {Q}, 0, {}, Ks);
	QK_elt = n.add(NLAYER(name + "_QK_elt", PTP, K=numG*kv_len, H=len, W=1), {QK});
	QKV = n.add(NLAYER(name + "_QKV", GroupConv, H=len, W=1, C=numG*kv_len, K=numG*gSize, G=numG), {QK_elt}, 0, {}, {V});
	return n.add(NLAYER(name + "_FC", Conv, H=len, W=1, C=numG*gSize), {QKV});
}

static lid_t add_trans_block(
		Network& n, const std::string& name,
		len_t len, len_t numG, len_t gSize, len_t ff_len, len_t decode_len,
		lid_t prev
){

	lid_t next_prev;
	next_prev = add_attention(n, name, len, numG, gSize, decode_len, prev);
	prev = n.add(NLAYER(name + "_elt1", Eltwise, K=numG*gSize, H=len, W=1, N=2), {prev, next_prev});
	n.add(NLAYER(name + "_feedfwd1", Conv, C=numG*gSize, K=ff_len, H=len, W=1));
	next_prev = n.add(NLAYER(name + "_feedfwd2", Conv, C=ff_len, K=numG*gSize, H=len, W=1));
	return n.add(NLAYER(name + "_elt2", Eltwise, K=numG*gSize, H=len, W=1, N=2), {prev, next_prev});
}

static Network create_transformer(
		len_t numG, len_t gSize, len_t nBlock, bool is_prefill,
		len_t vocab_len = 1000, len_t len = 512, len_t ff_len = 0
){
	// Default settings.
	if(ff_len == 0){
		ff_len = 4 * len;
	}

	len_t decode_len = 0;
	if(!is_prefill){
		decode_len = len;
		len = 1;
	}

	// Length of embedding
	len_t totG = numG * gSize;
	// Number of embedding
	len_t curH = len;

	lid_t block_prev;
	Network::layer_set prevs;
	Network n;

	InputData input_layer("input_layer", fmap_shape(totG, curH, 1));
	block_prev = n.add(NLAYER("word_embed", PTP, K=totG, H=curH, W=1), {}, 0, {input_layer});
	for(len_t i=1; i<=nBlock; ++i){
		block_prev = add_trans_block(n, "block"+std::to_string(i), len, numG, gSize, ff_len, decode_len, block_prev);
	}
	n.add(NLAYER("proj", Conv, C=totG, K=vocab_len, H=curH, W=1), {block_prev});
	return n;
};

/*
 * Since the complete networks have too many layers,
 * and all blocks in the network are identical,
 * a single block is provided for each network.
 *
 * To run the full network, one can uncomment the networks below.
 * Also remember to uncomment in "nns/nns.h", add the network in "main.cpp",
 * and increase MAX_BITS_IN_BS in "bitset.h".
 */

/*
 * BERT-Large
 *
 * numG       = 16
 * gSize      = 64
 * nBlock     = 24
 * is_prefill = true
*/
// const Network BERT = create_transformer(16, 64, 24, true);
const Network BERT_block = create_transformer(16, 64, 1, true);

/*
 * GPT2-XL at Prefill stage
 *
 * numG       = 25
 * gSize      = 64
 * nBlock     = 48
 * is_prefill = true
*/
// const Network GPT2_prefill = create_transformer(25, 64, 48, true);
const Network GPT2_prefill_block = create_transformer(25, 64, 1, true);

/*
 * GPT2-XL at Decode stage
 *
 * numG       = 25
 * gSize      = 64
 * nBlock     = 48
 * is_prefill = false
*/
// const Network GPT2_decode = create_transformer(25, 64, 48, false);
const Network GPT2_decode_block = create_transformer(25, 64, 1, false);

/*
 * Llama-2 7B
 * n_heads=32, n_kv_heads=32, dim=4096, head_dim=128, FFN=11008, n_layers=32
 * numG=32, gSize=128, ff_len=11008, max_seq_len=4096
 * Sequence lengths: 4096, 2048, 1024, 512
 */
const Network Llama2_7B_prefill_L4096  = create_transformer(32,128,1,true, 1000,4096,11008);
const Network Llama2_7B_prefill_L2048  = create_transformer(32,128,1,true, 1000,2048,11008);
const Network Llama2_7B_prefill_L1024  = create_transformer(32,128,1,true, 1000,1024,11008);
const Network Llama2_7B_prefill_L512   = create_transformer(32,128,1,true, 1000, 512,11008);
const Network Llama2_7B_decode_L4096   = create_transformer(32,128,1,false,1000,4096,11008);
const Network Llama2_7B_decode_L2048   = create_transformer(32,128,1,false,1000,2048,11008);
const Network Llama2_7B_decode_L1024   = create_transformer(32,128,1,false,1000,1024,11008);
const Network Llama2_7B_decode_L512    = create_transformer(32,128,1,false,1000, 512,11008);

/*
 * Llama-2 13B
 * n_heads=40, n_kv_heads=40, dim=5120, head_dim=128, FFN=13824, n_layers=40
 * numG=40, gSize=128, ff_len=13824, max_seq_len=4096
 * Sequence lengths: 4096, 2048, 1024, 512
 */
const Network Llama2_13B_prefill_L4096 = create_transformer(40,128,1,true, 1000,4096,13824);
const Network Llama2_13B_prefill_L2048 = create_transformer(40,128,1,true, 1000,2048,13824);
const Network Llama2_13B_prefill_L1024 = create_transformer(40,128,1,true, 1000,1024,13824);
const Network Llama2_13B_prefill_L512  = create_transformer(40,128,1,true, 1000, 512,13824);
const Network Llama2_13B_decode_L4096  = create_transformer(40,128,1,false,1000,4096,13824);
const Network Llama2_13B_decode_L2048  = create_transformer(40,128,1,false,1000,2048,13824);
const Network Llama2_13B_decode_L1024  = create_transformer(40,128,1,false,1000,1024,13824);
const Network Llama2_13B_decode_L512   = create_transformer(40,128,1,false,1000, 512,13824);

/*
 * Llama-3.2 3B
 * n_heads=24, n_kv_heads=8, dim=3072, head_dim=128, FFN=8192, n_layers=28
 * numG=8, gSize=128, ff_len=8192, max_seq_len=131072 (practical cap=8192)
 * Sequence lengths: 8192, 4096, 2048, 1024
 */
const Network Llama3_3B_prefill_L8192  = create_transformer(8,128,1,true, 1000,8192,8192);
const Network Llama3_3B_prefill_L4096  = create_transformer(8,128,1,true, 1000,4096,8192);
const Network Llama3_3B_prefill_L2048  = create_transformer(8,128,1,true, 1000,2048,8192);
const Network Llama3_3B_prefill_L1024  = create_transformer(8,128,1,true, 1000,1024,8192);
const Network Llama3_3B_decode_L8192   = create_transformer(8,128,1,false,1000,8192,8192);
const Network Llama3_3B_decode_L4096   = create_transformer(8,128,1,false,1000,4096,8192);
const Network Llama3_3B_decode_L2048   = create_transformer(8,128,1,false,1000,2048,8192);
const Network Llama3_3B_decode_L1024   = create_transformer(8,128,1,false,1000,1024,8192);

/*
 * Llama-3 8B
 * n_heads=32, n_kv_heads=8, dim=4096, head_dim=128, FFN=14336, n_layers=32
 * numG=8, gSize=128, ff_len=14336, max_seq_len=131072 (practical cap=8192)
 * Sequence lengths: 8192, 4096, 2048, 1024
 */
const Network Llama3_8B_prefill_L8192  = create_transformer(8,128,1,true, 1000,8192,14336);
const Network Llama3_8B_prefill_L4096  = create_transformer(8,128,1,true, 1000,4096,14336);
const Network Llama3_8B_prefill_L2048  = create_transformer(8,128,1,true, 1000,2048,14336);
const Network Llama3_8B_prefill_L1024  = create_transformer(8,128,1,true, 1000,1024,14336);
const Network Llama3_8B_decode_L8192   = create_transformer(8,128,1,false,1000,8192,14336);
const Network Llama3_8B_decode_L4096   = create_transformer(8,128,1,false,1000,4096,14336);
const Network Llama3_8B_decode_L2048   = create_transformer(8,128,1,false,1000,2048,14336);
const Network Llama3_8B_decode_L1024   = create_transformer(8,128,1,false,1000,1024,14336);

/*
 * Llama-3 70B
 * n_heads=64, n_kv_heads=8, dim=8192, head_dim=128, FFN=28672, n_layers=80
 * numG=8, gSize=128, ff_len=28672, max_seq_len=131072 (practical cap=8192)
 * Sequence lengths: 8192, 4096, 2048, 1024
 */
const Network Llama3_70B_prefill_L8192 = create_transformer(8,128,1,true, 1000,8192,28672);
const Network Llama3_70B_prefill_L4096 = create_transformer(8,128,1,true, 1000,4096,28672);
const Network Llama3_70B_prefill_L2048 = create_transformer(8,128,1,true, 1000,2048,28672);
const Network Llama3_70B_prefill_L1024 = create_transformer(8,128,1,true, 1000,1024,28672);
const Network Llama3_70B_decode_L8192  = create_transformer(8,128,1,false,1000,8192,28672);
const Network Llama3_70B_decode_L4096  = create_transformer(8,128,1,false,1000,4096,28672);
const Network Llama3_70B_decode_L2048  = create_transformer(8,128,1,false,1000,2048,28672);
const Network Llama3_70B_decode_L1024  = create_transformer(8,128,1,false,1000,1024,28672);

/*
 * OPT-6.7B
 * n_heads=32, n_kv_heads=32, dim=4096, head_dim=128, FFN=16384, n_layers=32
 * numG=32, gSize=128, ff_len=16384, max_seq_len=2048
 * Sequence lengths: 2048, 1024, 512, 256
 */
const Network OPT_6p7B_prefill_L2048 = create_transformer(32,128,1,true, 1000,2048,16384);
const Network OPT_6p7B_prefill_L1024 = create_transformer(32,128,1,true, 1000,1024,16384);
const Network OPT_6p7B_prefill_L512  = create_transformer(32,128,1,true, 1000, 512,16384);
const Network OPT_6p7B_prefill_L256  = create_transformer(32,128,1,true, 1000, 256,16384);
const Network OPT_6p7B_decode_L2048  = create_transformer(32,128,1,false,1000,2048,16384);
const Network OPT_6p7B_decode_L1024  = create_transformer(32,128,1,false,1000,1024,16384);
const Network OPT_6p7B_decode_L512   = create_transformer(32,128,1,false,1000, 512,16384);
const Network OPT_6p7B_decode_L256   = create_transformer(32,128,1,false,1000, 256,16384);