import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';

type PerformancePoint = {
  context: number;
  throughput: number;
  accuracy: number;
  model: string;
};

export default function PerformanceCharts({ data }: { data: PerformancePoint[] }) {
  return <section className="panel">
    <div><span className="eyebrow">MEASURED PERFORMANCE</span>
      <h2>Throughput and retrieval versus actual prompt size</h2></div>
    <div className="chart"><ResponsiveContainer width="100%" height="100%">
      <LineChart data={data}>
        <CartesianGrid stroke="#23313e" />
        <XAxis dataKey="context" stroke="#8290a0" />
        <YAxis yAxisId="left" stroke="#62e6b4" />
        <YAxis yAxisId="right" orientation="right" domain={[0, 100]} stroke="#8c9bec" />
        <Tooltip contentStyle={{ background: '#111923', border: '1px solid #2a3948' }} />
        <Legend />
        <Line yAxisId="left" type="monotone" dataKey="throughput"
          name="output tokens/s" stroke="#62e6b4" />
        <Line yAxisId="right" type="monotone" dataKey="accuracy"
          name="exact retrieval %" stroke="#8c9bec" />
      </LineChart>
    </ResponsiveContainer></div>
  </section>;
}
