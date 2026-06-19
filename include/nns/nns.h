#ifndef NNS_H
#define NNS_H

#include "network.h"
#include "util.h"

extern const Network darknet19;

extern const Network googlenet;

extern const Network inception_resnet_v1;

extern const Network resnet50;
extern const Network resnet101;
extern const Network resnet152;

//extern Network vgg16;
extern const Network vgg19;

extern const Network zfnet;
extern const Network alexnet;
extern const Network densenet;

extern const Network gnmt;
extern const Network lstm;

extern const Network transformer;
extern const Network transformer_cell;

extern const Network PNASNet;
extern const Network resnext50;

// extern const Network BERT;
extern const Network BERT_block;
// extern const Network GPT2_prefill;
extern const Network GPT2_prefill_block;
// extern const Network GPT2_decode;
extern const Network GPT2_decode_block;

// Llama-2 7B (seq_len = 4096/2048/1024/512)
extern const Network Llama2_7B_prefill_L4096;
extern const Network Llama2_7B_prefill_L2048;
extern const Network Llama2_7B_prefill_L1024;
extern const Network Llama2_7B_prefill_L512;
extern const Network Llama2_7B_decode_L4096;
extern const Network Llama2_7B_decode_L2048;
extern const Network Llama2_7B_decode_L1024;
extern const Network Llama2_7B_decode_L512;

// Llama-2 13B (seq_len = 4096/2048/1024/512)
extern const Network Llama2_13B_prefill_L4096;
extern const Network Llama2_13B_prefill_L2048;
extern const Network Llama2_13B_prefill_L1024;
extern const Network Llama2_13B_prefill_L512;
extern const Network Llama2_13B_decode_L4096;
extern const Network Llama2_13B_decode_L2048;
extern const Network Llama2_13B_decode_L1024;
extern const Network Llama2_13B_decode_L512;

// Llama-3.2 3B (seq_len = 8192/4096/2048/1024)
extern const Network Llama3_3B_prefill_L8192;
extern const Network Llama3_3B_prefill_L4096;
extern const Network Llama3_3B_prefill_L2048;
extern const Network Llama3_3B_prefill_L1024;
extern const Network Llama3_3B_decode_L8192;
extern const Network Llama3_3B_decode_L4096;
extern const Network Llama3_3B_decode_L2048;
extern const Network Llama3_3B_decode_L1024;

// Llama-3 8B (seq_len = 8192/4096/2048/1024)
extern const Network Llama3_8B_prefill_L8192;
extern const Network Llama3_8B_prefill_L4096;
extern const Network Llama3_8B_prefill_L2048;
extern const Network Llama3_8B_prefill_L1024;
extern const Network Llama3_8B_decode_L8192;
extern const Network Llama3_8B_decode_L4096;
extern const Network Llama3_8B_decode_L2048;
extern const Network Llama3_8B_decode_L1024;

// Llama-3 70B (seq_len = 8192/4096/2048/1024)
extern const Network Llama3_70B_prefill_L8192;
extern const Network Llama3_70B_prefill_L4096;
extern const Network Llama3_70B_prefill_L2048;
extern const Network Llama3_70B_prefill_L1024;
extern const Network Llama3_70B_decode_L8192;
extern const Network Llama3_70B_decode_L4096;
extern const Network Llama3_70B_decode_L2048;
extern const Network Llama3_70B_decode_L1024;

// OPT-6.7B (seq_len = 2048/1024/512/256)
extern const Network OPT_6p7B_prefill_L2048;
extern const Network OPT_6p7B_prefill_L1024;
extern const Network OPT_6p7B_prefill_L512;
extern const Network OPT_6p7B_prefill_L256;
extern const Network OPT_6p7B_decode_L2048;
extern const Network OPT_6p7B_decode_L1024;
extern const Network OPT_6p7B_decode_L512;
extern const Network OPT_6p7B_decode_L256;

Network gen_network(std::string model_name);
#endif // NNS_H