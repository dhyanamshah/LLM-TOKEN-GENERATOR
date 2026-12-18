// Single-layer decode attention over a streamed, block-quantized KV cache (4 heads x 24, blocks of 8, pow2 exponent).
// Stream: T K-records then T V-records. Record = [exponent beat (12 exps)] + mantissa beats (int8: 6, int4: 3), 16 B each.
// Phases: K (scores) -> softmax (max, exp via 2^-x LUT, sum) -> reciprocal -> V (weighted sum) -> output. Prefetcher runs across phases.
module attn #(parameter T=64, KF=8, VF=4, LANES=64, DEPTH=128, BURST=4, DIVLAT=40)(
  input  logic clk, rst, start,
  output logic done,
  output logic req_valid, output integer req_addr, req_len,
  input  logic req_ready, rsp_valid, input logic [127:0] rsp_data);
  localparam RK=(KF==8)?7:4, RV=(VF==8)?7:4, NK=T*RK, NV=T*RV, NBEAT=NK+NV;
  localparam ELK=(KF==8)?16:32, ELV=(VF==8)?16:32, CPK=(ELK+LANES-1)/LANES, CPV=(ELV+LANES-1)/LANES;
  reg signed [7:0] q [0:95]; reg [31:0] mult [0:3]; reg [16:0] tab [0:255];
  reg signed [63:0] u [0:4*T-1]; reg [31:0] p [0:4*T-1];
  reg signed [63:0] A [0:95]; reg signed [63:0] o [0:95];
  reg signed [63:0] bsum [0:11], umax [0:3], den [0:3]; reg [63:0] R [0:3];
  reg [127:0] fifo [0:DEPTH-1]; reg [7:0] exps [0:15]; reg [127:0] cur;
  reg cur_valid, active;
  integer phase, ctr, fh, ft, fc, fetch_beat, inflight, consumed, pop_idx, cur_idx, slice, len;
  integer cycles, starve, mac, beats_rx, ck, csm, cv, idx, rk, t, e, f, h, i, j, l, b; reg fin;
  integer m; reg signed [63:0] S, mm, pp, vint, d, n; reg [31:0] pv; reg [63:0] denu;
  reg signed [127:0] a128, rr, prod;
  initial begin $readmemh("q.hex", q); $readmemh("mult.hex", mult); $readmemh("tab.hex", tab); end
  always @(posedge clk) begin
    req_valid <= 0; done <= 0;
    if (rst) begin active<=0; cur_valid<=0; end
    else if (start && !active) begin
      active<=1; cur_valid=0; phase=0; ctr=0; fh=0; ft=0; fc=0; fetch_beat=0; inflight=0; consumed=0; pop_idx=0; slice=0;
      cycles=0; starve=0; mac=0; beats_rx=0; ck=0; csm=0; cv=0;
      for (b=0;b<12;b=b+1) bsum[b]=0; for (b=0;b<96;b=b+1) A[b]=0; for (h=0;h<4;h=h+1) den[h]=0;
    end else if (active) begin
      cycles = cycles+1; fin = 0;
      if (phase==0) ck=ck+1; else if (phase<4) csm=csm+1; else cv=cv+1;
      if (rsp_valid) begin fifo[ft]=rsp_data; ft=(ft+1)%DEPTH; fc=fc+1; inflight=inflight-1; beats_rx=beats_rx+1; end
      if (phase==0 && cur_valid) begin
        idx=cur_idx; rk=idx%RK; t=idx/RK;
        if (rk==0) begin for (i=0;i<12;i=i+1) exps[i]=cur[8*i+:8]; fin=1; end
        else begin
          mac=mac+1;
          for (l=0;l<LANES;l=l+1) begin
            f=slice*LANES+l;
            if (f<ELK) begin e=(rk-1)*ELK+f; if (KF==8) m=$signed(cur[8*f+:8]); else m=$signed(cur[4*f+:4]); bsum[e/8]=bsum[e/8]+m*q[e]; end
          end
          slice=slice+1;
          if (slice==CPK) begin
            fin=1;
            if (rk==RK-1) for (h=0;h<4;h=h+1) begin
              S=0; for (j=0;j<3;j=j+1) begin S=S+(bsum[h*3+j]<<<exps[h*3+j]); bsum[h*3+j]=0; end
              mm=mult[h]; u[h*T+t]=(S*mm)>>>24;
            end
          end
        end
      end
      if (phase==4 && cur_valid) begin
        idx=cur_idx-NK; rk=idx%RV; t=idx/RV;
        if (rk==0) begin for (i=0;i<12;i=i+1) exps[i]=cur[8*i+:8]; fin=1; end
        else begin
          mac=mac+1;
          for (l=0;l<LANES;l=l+1) begin
            f=slice*LANES+l;
            if (f<ELV) begin
              e=(rk-1)*ELV+f; h=e/24; if (VF==8) m=$signed(cur[8*f+:8]); else m=$signed(cur[4*f+:4]);
              pp=p[h*T+t]; vint=m; vint=vint<<<exps[e/8]; A[e]=A[e]+pp*vint;
            end
          end
          slice=slice+1; if (slice==CPV) fin=1;
        end
      end
      if (fin) begin consumed=consumed+1; cur_valid=0; end
      // softmax / reciprocal / output phases (no stream consumption)
      if (phase==0 && consumed==NK && !cur_valid) begin phase=1; ctr=0; end
      else if (phase==1) begin
        for (h=0;h<4;h=h+1) if (ctr==0 || u[h*T+ctr]>umax[h]) umax[h]=u[h*T+ctr];
        ctr=ctr+1; if (ctr==T) begin phase=2; ctr=0; end
      end else if (phase==2) begin
        for (h=0;h<4;h=h+1) begin
          d=umax[h]-u[h*T+ctr]; n=d>>>12; f=d[11:4];
          pv=(n>=17)?0:(tab[f]>>n); p[h*T+ctr]=pv; den[h]=den[h]+pv;
        end
        ctr=ctr+1; if (ctr==T) begin phase=3; ctr=0; end
      end else if (phase==3) begin
        ctr=ctr+1;
        if (ctr==DIVLAT) begin for (h=0;h<4;h=h+1) begin denu=den[h]; R[h]=(64'd1<<40)/denu; end phase=4; slice=0; end
      end
      if (phase==5) begin
        for (e=0;e<96;e=e+1) begin a128=A[e]; rr=$signed({64'b0,R[e/24]}); prod=a128*rr; o[e]=prod>>>40; end
        active<=0; done<=1;
      end
      // pop next beat
      if (!cur_valid && fc>0 && ((phase==0 && pop_idx<NK) || (phase==4 && pop_idx<NBEAT))) begin
        cur=fifo[fh]; fh=(fh+1)%DEPTH; fc=fc-1; cur_idx=pop_idx; pop_idx=pop_idx+1; cur_valid=1; slice=0;
      end else if (!cur_valid && (phase==0 || phase==4) && consumed<NBEAT) starve=starve+1;
      if (phase==4 && consumed==NBEAT && !cur_valid) phase=5;
      len=(NBEAT-fetch_beat<BURST)?NBEAT-fetch_beat:BURST;
      if (fetch_beat<NBEAT && req_ready && fc+inflight+len<=DEPTH) begin
        req_valid<=1; req_addr<=fetch_beat; req_len<=len; fetch_beat=fetch_beat+len; inflight=inflight+len;
      end
    end
  end
endmodule
