// Streaming MXINT4 matvec engine: y[b][n] = sum_k W[k][n] * x[b][k], W block-scaled (32 x int4 mantissa, 2^e scale).
// Memory stream, per super-group of 16 blocks = 17 beats of 16 B:  [exponent beat][16 mantissa beats].  4.25 bits/weight.
// Decoupled prefetcher issues BURST-beat requests while credits (FIFO space) remain; consumer MACs LANES per cycle.
module mxengine #(parameter K=96, N=288, BATCH=1, LANES=64, DEPTH=16, BURST=4)(
  input  logic clk, rst, start,
  output logic done,
  output logic req_valid, output integer req_addr, req_len,
  input  logic req_ready, rsp_valid, input logic [127:0] rsp_data);
  localparam KB=K/32, NBLK=N*KB, NGRP=(NBLK+15)/16, NBEAT=NGRP*17, CPB=(32*BATCH+LANES-1)/LANES;
  reg signed [7:0]  xq [0:BATCH*K-1];
  reg signed [63:0] y  [0:BATCH*N-1];
  reg signed [63:0] bsum [0:BATCH-1], acc [0:BATCH-1];
  reg [127:0] fifo [0:DEPTH-1];
  reg [7:0] exps [0:15];
  reg [127:0] cur; reg cur_valid, active;
  integer fh, ft, fc, fetch_beat, inflight, consumed, pop_idx, cur_idx, slice, cycles, starve, mac_cycles, beats_rx;
  integer len, bi, gblk, kb, f, b, i, l; reg fin; reg signed [3:0] nib;
  initial $readmemh("xq.hex", xq);
  always @(posedge clk) begin
    req_valid <= 0; done <= 0;
    if (rst) begin active<=0; cur_valid<=0; end
    else begin
      if (start && !active) begin
        active<=1; cur_valid=0; fh=0; ft=0; fc=0; fetch_beat=0; inflight=0; consumed=0; pop_idx=0; cycles=0; starve=0; mac_cycles=0; beats_rx=0;
        for (b=0;b<BATCH;b=b+1) begin acc[b]=0; bsum[b]=0; end
      end else if (active) begin
        cycles = cycles+1;
        if (rsp_valid) begin fifo[ft]=rsp_data; ft=(ft+1)%DEPTH; fc=fc+1; inflight=inflight-1; beats_rx=beats_rx+1; end
        fin = 0;
        if (cur_valid) begin
          if (cur_idx%17==0) begin
            for (i=0;i<16;i=i+1) exps[i] = cur[8*i+:8]; fin = 1;
          end else begin
            bi = (cur_idx%17)-1; gblk = (cur_idx/17)*16+bi; kb = gblk%KB;
            if (gblk>=NBLK) fin = 1;
            else begin
              mac_cycles = mac_cycles+1;
              for (l=0;l<LANES;l=l+1) begin
                f = slice*LANES+l;
                if (f<32*BATCH) begin b=f/32; i=f%32; nib = cur[4*i+:4]; bsum[b] = bsum[b] + nib*xq[b*K+kb*32+i]; end
              end
              slice = slice+1;
              if (slice==CPB) begin
                fin = 1;
                for (b=0;b<BATCH;b=b+1) begin
                  acc[b] = acc[b] + (bsum[b] <<< exps[bi]); bsum[b] = 0;
                  if (kb==KB-1) begin y[b*N+gblk/KB] = acc[b]; acc[b] = 0; end
                end
              end
            end
          end
          if (fin) begin consumed = consumed+1; cur_valid = 0; end
        end
        if (!cur_valid && fc>0) begin cur = fifo[fh]; fh=(fh+1)%DEPTH; fc=fc-1; cur_idx=pop_idx; pop_idx=pop_idx+1; cur_valid=1; slice=0; end
        else if (!cur_valid && consumed<NBEAT) starve = starve+1;
        len = (NBEAT-fetch_beat<BURST) ? NBEAT-fetch_beat : BURST;
        if (fetch_beat<NBEAT && req_ready && fc+inflight+len<=DEPTH) begin
          req_valid<=1; req_addr<=fetch_beat; req_len<=len; fetch_beat=fetch_beat+len; inflight=inflight+len;
        end
        if (consumed==NBEAT) begin active<=0; done<=1; end
      end
    end
  end
endmodule
