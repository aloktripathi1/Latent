import { redirect } from "next/navigation";
import REGISTRY from "@/algorithms/registry";

export default function Home() {
  const first = REGISTRY[0];
  if (first) redirect(`/algo/${first.meta.id}`);
  return null;
}
