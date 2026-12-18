module tb;
  parameter K=96,N=288,BATCH=1,LANES=64,DEPTH=16,BURST=4,LAT=20,GAP=0;
  localparam NBLK=N*(K/32), NBEAT=((NBLK+15)/16)*17;
  bit clk, rst, start; wire done, req_valid; wire integer req_addr, req_len;
  reg req_ready, rsp_valid; reg [127:0] rsp_data;
  mxengine #(K,N,BATCH,LANES,DEPTH,BURST) dut(.*);
  always #5 clk=~clk;
  reg [7:0] mem [0:NBEAT*16-1]; reg [63:0] expect_y [0:BATCH*N-1];
  integer q_addr[0:63], q_len[0:63], q_time[0:63]; integer qh=0,qt=0,qc=0,cyc=0,cur_a=0,cur_l=0,gapc=0, i, bad, total, issued=0;
  reg [127:0] tmp;
  always @(posedge clk) begin
    cyc = cyc+1;
    if (req_valid) begin if (qc>=64) begin $display("QUEUE OVERFLOW"); $finish; end q_addr[qt]=req_addr; q_len[qt]=req_len; q_time[qt]=cyc; qt=(qt+1)%64; qc=qc+1; issued=issued+req_len; end
    rsp_valid <= 0;
    if (cur_l>0) begin
      if (gapc==0) begin
        for (i=0;i<16;i=i+1) tmp[8*i+:8] = mem[cur_a*16+i];
        rsp_data <= tmp; rsp_valid <= 1; cur_a=cur_a+1; cur_l=cur_l-1; gapc=GAP;
      end else gapc=gapc-1;
    end
    if (cur_l==0 && qc>0 && cyc>=q_time[qh]+LAT) begin cur_a=q_addr[qh]; cur_l=q_len[qh]; qh=(qh+1)%64; qc=qc-1; end
    req_ready <= (qc<56);
  end
  initial begin
    $readmemh("mem.hex", mem); $readmemh("expect.hex", expect_y);
    req_ready=1; rsp_valid=0; rst=1; repeat(3) @(negedge clk); rst=0; @(negedge clk); start=1; @(negedge clk); start=0;
    wait(done); @(posedge clk);
    bad=0; for (i=0;i<BATCH*N;i=i+1) if ($signed(dut.y[i])!==$signed(expect_y[i])) bad=bad+1;
    $display("RESULT cycles=%0d beats=%0d starve=%0d mac=%0d bad=%0d nbeat=%0d", dut.cycles, dut.beats_rx, dut.starve, dut.mac_cycles, bad, NBEAT);
    $finish;
  end
  initial begin #50000000; $display("TIMEOUT"); $finish; end
endmodule
